//! Where things are and which way they face: the calls that move, turn and
//! hide characters and the level's placed objects (super objects), and the
//! vector functions the scripts use to steer.
//!
//! An object looks along its −Y axis (its *sighting*; scripts walk forward
//! with a speed of (0, −1, 0), and the level's camera looks that way), X is
//! its *horizon* and Z its *banking*, up. Turning is about an object's own
//! axes, through its place. Moving an object by script does not look at what is in
//! the way yet (the `Type1` calls take a list of characters to collide with:
//! step 5).

use glam::{Mat3, Mat4, Vec3};

use crate::value::Value;
use crate::world::{ActorId, World};

/// The axes of a transform, each of length 1.
pub(crate) fn rot_of(m: &Mat4) -> Mat3 {
    Mat3::from_cols(m.x_axis.truncate().normalize_or(Vec3::X), m.y_axis.truncate().normalize_or(Vec3::Y), m.z_axis.truncate().normalize_or(Vec3::Z))
}

pub(crate) fn compose(r: Mat3, p: Vec3) -> Mat4 {
    Mat4::from_cols(r.x_axis.extend(0.0), r.y_axis.extend(0.0), r.z_axis.extend(0.0), p.extend(1.0))
}

/// Turned by `angle` (radians) about an axis given in the object's own frame.
pub(crate) fn turned(m: &Mat4, axis: Vec3, angle: f32) -> Mat4 {
    let axis = axis.normalize_or_zero();
    if axis == Vec3::ZERO {
        return *m;
    }
    compose(rot_of(m) * Mat3::from_axis_angle(axis, angle), m.w_axis.truncate())
}

/// Turned about a point given in the object's own frame instead of its origin.
pub(crate) fn turned_about(m: &Mat4, axis: Vec3, angle: f32, pivot: Vec3) -> Mat4 {
    let before = rot_of(m);
    let turned = turned(m, axis, angle);
    let after = rot_of(&turned);
    let at = m.w_axis.truncate() + before * pivot - after * pivot;
    compose(after, at)
}

/// The matrix of an object that looks along `sighting` with its top
/// towards `up`: X (its horizon) is the side, right-handed with Y and Z.
/// Always produces an orthonormal basis even when `sighting` is pitched.
fn looking(sighting: Vec3, top: Vec3, at: Vec3) -> Mat4 {
    let y = (-sighting).normalize_or(Vec3::NEG_Y);
    let mut x = y.cross(top);
    if x.length_squared() < 1e-10 {
        let fallback = if y.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        x = y.cross(fallback);
    }
    let x = x.normalize();
    let z = x.cross(y).normalize();
    compose(Mat3::from_cols(x, y, z), at)
}

/// Faces along `forward`. An upright object (`upright`) turns about Z only;
/// otherwise it tips to look along the vector.
pub(crate) fn facing(m: &Mat4, forward: Vec3, upright: bool) -> Mat4 {
    let forward = if upright { Vec3::new(forward.x, forward.y, 0.0) } else { forward };
    if forward.length_squared() < 1e-10 {
        return *m;
    }
    let f = forward.normalize();
    // straight up or down the top is the one it had
    let top = if Vec3::Z.cross(f).length_squared() > 1e-8 { Vec3::Z } else { rot_of(m).z_axis };
    looking(f, top, m.w_axis.truncate())
}

/// Faces along `sighting` with its top towards `banking`.
pub(crate) fn oriented(m: &Mat4, sighting: Vec3, banking: Vec3) -> Mat4 {
    let f = sighting.normalize_or_zero();
    if f == Vec3::ZERO {
        return *m;
    }
    // the top, made square with the facing
    let top = banking - f * banking.dot(f);
    let z = if top.length_squared() > 1e-8 { top.normalize() } else { rot_of(m).z_axis - f * rot_of(m).z_axis.dot(f) };
    looking(f, z.normalize_or(Vec3::Z), m.w_axis.truncate())
}

/// Faces along `sighting` with its horizon (local `+X`) towards `horizon`
/// (`SetFullPersoOrientation(..., mode = 1)`, used by `YAM_Poing` while Rayman
/// swings from a LockJaw hook). Right-handed: `y = -sighting`, `z = x × y`.
pub(crate) fn oriented_by_horizon(m: &Mat4, sighting: Vec3, horizon: Vec3) -> Mat4 {
    let f = sighting.normalize_or_zero();
    if f == Vec3::ZERO {
        return *m;
    }
    let y = -f;
    let x_raw = horizon - y * horizon.dot(y);
    let x = if x_raw.length_squared() > 1e-8 {
        x_raw.normalize()
    } else {
        let cur_x = rot_of(m).x_axis;
        (cur_x - y * cur_x.dot(y)).normalize_or(Vec3::X)
    };
    let z = x.cross(y).normalize_or(Vec3::Z);
    compose(Mat3::from_cols(x, y, z), m.w_axis.truncate())
}

/// Faces with its top (`+Z`, banking) along `banking` and its sighting (`-Y`)
/// towards `sighting` projected perpendicular to `banking`
/// (`SetFullPersoOrientation(..., mode = 2)`, used by underwater swimming
/// `YLT_RaymanModel.rule[49]`/`rule[54]`, slope sliding `rule[29]`, and
/// LockJaw leveling `rule[6]`).
pub(crate) fn oriented_by_banking(m: &Mat4, banking: Vec3, sighting: Vec3) -> Mat4 {
    let z = banking.normalize_or_zero();
    if z == Vec3::ZERO {
        return *m;
    }
    let cur = rot_of(m);
    let proj = |v: Vec3| v - z * v.dot(z);
    let f = [sighting, -cur.y_axis, cur.z_axis, cur.x_axis.cross(z)]
        .into_iter()
        .map(proj)
        .find(|v| v.length_squared() > 1e-8)
        .map(Vec3::normalize)
        .unwrap_or_else(|| {
            let alt = if z.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            z.cross(alt).normalize()
        });
    looking(f, z, m.w_axis.truncate())
}

/// Applies `SetFullPersoOrientation` / `SetFullPersoOrientationWithOffset` /
/// `SetFullModuleOrientation` according to CPA's axis-pair mode:
/// - `mode == 0`: `(a = sighting, b = banking)` (`sighting` primary)
/// - `mode == 1`: `(a = sighting, b = horizon)` (`sighting` primary)
/// - `mode == 2`: `(a = banking, b = sighting)` (`banking` primary; when `b`
///   is zero or parallel to `a`, keeps current sighting projected perpendicular
///   to `a`, e.g. leveling upright after a swing or underwater loop-the-loop).
pub(crate) fn oriented_mode(m: &Mat4, a: Vec3, b: Vec3, mode: i32) -> Mat4 {
    match mode {
        1 => oriented_by_horizon(m, a, b),
        2 => oriented_by_banking(m, a, b),
        _ => oriented(m, a, b),
    }
}

/// The angle from `a` to `b` in degrees, seen along an axis: 0 about Z (a turn
/// to the left is positive), 1 about Y, 2 about X.
fn vector_angle(a: Vec3, b: Vec3, mode: i32) -> f32 {
    let axis = match mode {
        1 => Vec3::Y,
        2 => Vec3::X,
        _ => Vec3::Z,
    };
    let (a, b) = (a - axis * a.dot(axis), b - axis * b.dot(axis));
    if a.length_squared() < 1e-12 || b.length_squared() < 1e-12 {
        return 0.0;
    }
    let angle = a.angle_between(b);
    let sign = if axis.dot(a.cross(b)) < 0.0 { -1.0 } else { 1.0 };
    (angle * sign).to_degrees()
}

impl World {
    fn spo_arg(&self, args: &[Value], i: usize) -> Option<usize> {
        args.get(i).and_then(|v| v.ptr()).and_then(|p| self.spo_by_at.get(&p).copied())
    }

    /// Changes where an object is, propagating the delta transform to any
    /// descendant SPOs and returning `Some(delta)` when the transform changed.
    fn spo_edit(&mut self, i: usize, f: impl FnOnce(&Mat4) -> Mat4) -> Option<Mat4> {
        let old = self.spos[i].world;
        let new = f(&old);
        if new == old {
            return None;
        }
        let delta = new * old.inverse();
        self.spos[i].world = new;
        self.spos[i].version = self.spos[i].version.wrapping_add(1);
        let children = self.spos[i].children.clone();
        for c in children {
            let child = &mut self.spos[c];
            child.world = delta * child.world;
            child.version = child.version.wrapping_add(1);
        }
        Some(delta)
    }

    /// Carries the passengers (`PersoArray` or single `Perso`) listed by the
    /// `…Type1` / `…Type2` SPO transform procedures along with `delta`, plus any
    /// attached waypoints passed as a 4th argument to `…Type2`.
    fn spo_move_passengers(&mut self, delta: Mat4, riders: Option<&Value>, wps: Option<&Value>) {
        let rot = Mat3::from_mat4(delta);
        let pure_translation = (rot.x_axis - Vec3::X).length_squared() < 1e-10
            && (rot.y_axis - Vec3::Y).length_squared() < 1e-10
            && (rot.z_axis - Vec3::Z).length_squared() < 1e-10;
        let mut actors = Vec::new();
        match riders {
            Some(Value::Array(items)) => {
                for item in items {
                    if let Some(a) = self.actor_of_value(item) {
                        if !actors.contains(&a) {
                            actors.push(a);
                        }
                    }
                }
            }
            Some(v) => {
                if let Some(a) = self.actor_of_value(v) {
                    actors.push(a);
                }
            }
            None => {}
        }
        for a in actors {
            if !self.actors[a].active || self.actors[a].template {
                continue;
            }
            let prev = self.actors[a].position();
            let new_pos = delta.transform_point3(prev);
            if pure_translation {
                self.actors[a].set_position(new_pos);
            } else {
                let new_fwd = delta.transform_vector3(self.actors[a].sighting());
                let base = compose(self.actors[a].rotation(), new_pos);
                self.actors[a].transform = facing(&base, new_fwd, true);
            }
            self.actors[a].spo_carried_this_tick = true;
            self.update_actor_sector(a, prev);
        }
        if let Some(Value::Array(items)) = wps {
            for item in items {
                if let Some(p) = item.ptr() {
                    if let Some(w) = self.waypoints.get_mut(&p) {
                        if w.parent.is_none() {
                            w.position = delta.transform_point3(w.position);
                        }
                    }
                }
            }
        }
    }

    fn spo_flag(&mut self, i: usize, bit: i32, on: bool) {
        let Some(mask) = u32::try_from(bit).ok().filter(|b| *b < 32).map(|b| 1u32 << b) else { return };
        let spo = &mut self.spos[i];
        let flags = if on { spo.flags | mask } else { spo.flags & !mask };
        if flags != spo.flags {
            spo.flags = flags;
            spo.version = spo.version.wrapping_add(1);
        }
    }

    fn spo_flag_recursive(&mut self, i: usize, bit: i32, on: bool) {
        self.spo_flag(i, bit, on);
        let children = self.spos[i].children.clone();
        for c in children {
            self.spo_flag(c, bit, on);
        }
    }

    fn edit_transform(&mut self, a: ActorId, f: impl FnOnce(&Mat4) -> Mat4) {
        let actor = &mut self.actors[a];
        actor.transform = f(&actor.transform);
    }

    /// The functions about places, directions and vectors. `None` when `name`
    /// isn't one of them.
    pub(crate) fn spatial_function(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<Value> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let spo_world = |this: &World| -> Option<Mat4> {
            let p = args.first().and_then(|v| v.ptr())?;
            this.spo_by_at
                .get(&p)
                .map(|&i| this.spos[i].world)
                .or_else(|| this.static_spos.get(&p).copied())
        };
        let spo_axis = |this: &World, axis: fn(Mat3) -> Vec3| spo_world(this).map_or(Value::Vector(Vec3::ZERO), |w| Value::Vector(axis(rot_of(&w))));
        Some(match name {
            "GetSPOCoordinates" => spo_world(self).map_or(Value::Vector(Vec3::ZERO), |w| Value::Vector(w.w_axis.truncate())),
            "GetSPOSighting" => spo_axis(self, |r| -r.y_axis),
            "GetSPOHorizon" => spo_axis(self, |r| r.x_axis),
            "GetSPOBanking" => spo_axis(self, |r| r.z_axis),
            // the part of the first vector that lies along the second
            "VectorContribution" => {
                let along = arg(1).vector().normalize_or_zero();
                Value::Vector(along * arg(0).vector().dot(along))
            }
            "VectorAngle" => Value::Float(vector_angle(arg(0).vector(), arg(1).vector(), arg(2).int())),
            "VectorCos" => {
                let (a, b) = (arg(0).vector().normalize_or_zero(), arg(1).vector().normalize_or_zero());
                Value::Float(a.dot(b))
            }
            // Rebound velocity off a surface normal with restitution factor `k`
            // (`Rayman3.exe` `0x4d7910`): `k * (v - 2 * dot(v, n) * n)` so both
            // normal and tangential components damp by `k` on every bounce.
            "ComputeRebondVector" => {
                let (v, n, k) = (arg(0).vector(), arg(1).vector().normalize_or_zero(), arg(2).float());
                Value::Vector(if n == Vec3::ZERO { v * k } else { (v - 2.0 * v.dot(n) * n) * k })
            }
            // Vector from point `p` to the closest point on segment `[a, b]`.
            "VecteurPointSegment" => {
                let (p, a, b) = (arg(0).vector(), arg(1).vector(), arg(2).vector());
                let ab = b - a;
                let len2 = ab.length_squared();
                let closest = if len2 < 1e-12 { a } else { a + ab * ((p - a).dot(ab) / len2).clamp(0.0, 1.0) };
                Value::Vector(closest - p)
            }
            // Turn horizontally toward `target` by up to `max_deg` degrees; returns remaining angle.
            "TurnToPosition" => {
                let target = arg(0).vector();
                let max_deg = arg(1).float().abs();
                let to = target - self.actors[me].position();
                let cur = self.actors[me].sighting();
                let angle_deg = vector_angle(cur, to, 0);
                let step = angle_deg.clamp(-max_deg, max_deg);
                self.edit_transform(me, |m| turned(m, Vec3::Z, step.to_radians()));
                Value::Float(angle_deg - step)
            }
            "GetModuleRelativePosition" => {
                let ch = i16::try_from(arg(0).int()).ok();
                let pos = ch
                    .and_then(|c| self.channel_transform(me, c))
                    .map(|m| self.actors[me].render_transform().inverse().transform_point3(m.w_axis.truncate()));
                Value::Vector(pos.unwrap_or(Vec3::ZERO))
            }
            "GetModuleSighting" => {
                let ch = i16::try_from(arg(0).int()).ok();
                let world_space = args.get(1).map_or(true, Value::truthy);
                let world_v = ch.and_then(|c| self.channel_transform(me, c)).map_or(self.actors[me].sighting(), |m| -rot_of(&m).y_axis);
                let v = if world_space { world_v } else { self.actors[me].rotation().transpose() * world_v };
                Value::Vector(v)
            }
            "GetModuleBanking" => {
                let ch = i16::try_from(arg(0).int()).ok();
                let world_space = args.get(1).map_or(true, Value::truthy);
                let world_v = ch.and_then(|c| self.channel_transform(me, c)).map_or(self.actors[me].rotation().z_axis, |m| rot_of(&m).z_axis);
                let v = if world_space { world_v } else { self.actors[me].rotation().transpose() * world_v };
                Value::Vector(v)
            }
            _ => {
                let _ = me;
                return None;
            }
        })
    }

    /// The procedures about places and directions. `false` when `name` isn't
    /// one of them.
    /// Turns take degrees (`RotatePersoAroundZ(180f)`, `RotateSPOAroundX(SPO, 30f)`).
    pub(crate) fn spatial_procedure(&mut self, name: &str, args: &[Value], me: ActorId) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let angle = arg(0).float().to_radians();
        match name {
            // characters
            "RotatePersoAroundX" => self.edit_transform(me, |m| turned(m, Vec3::X, angle)),
            "RotatePersoAroundY" => self.edit_transform(me, |m| turned(m, Vec3::Y, angle)),
            "RotatePersoAroundZ" | "Turn2" => self.edit_transform(me, |m| turned(m, Vec3::Z, angle)),
            "RotatePersoAroundVector" => {
                let (axis, angle) = (arg(0).vector(), arg(1).float().to_radians());
                self.edit_transform(me, |m| turned(m, axis, angle));
            }
            "RotatePersoAroundVectorWithOffset" => {
                let (axis, angle, pivot) = (arg(0).vector(), arg(1).float().to_radians(), arg(2).vector());
                self.edit_transform(me, |m| turned_about(m, axis, angle, pivot));
            }
            "RotatePersoAroundXwithOffset" | "RotatePersoAroundYwithOffset" | "RotatePersoAroundZwithOffset" => {
                let axis = match name.as_bytes()[17] {
                    b'X' => Vec3::X,
                    b'Y' => Vec3::Y,
                    _ => Vec3::Z,
                };
                let pivot = arg(1).vector();
                self.edit_transform(me, |m| turned_about(m, axis, angle, pivot));
            }
            "SetPersoAbsolutePosition" => {
                let prev = self.actors[me].position();
                self.actors[me].set_position(arg(0).vector());
                self.update_actor_sector(me, prev);
            }
            "RelativeMovePerso" => {
                let by = arg(0).vector();
                let world_space = arg(1).truthy();
                let prev = self.actors[me].position();
                let a = &mut self.actors[me];
                let delta = if world_space { by } else { a.rotation() * by };
                let p = prev + delta;
                a.set_position(p);
                self.update_actor_sector(me, prev);
            }
            "ZoomPerso" => self.actors[me].scale = arg(0).vector(),
            "ChangePersoSighting" => {
                let forward = arg(0).vector();
                self.edit_transform(me, |m| facing(m, forward, true));
            }
            "ChangePersoAnySighting" => {
                let forward = arg(0).vector();
                self.edit_transform(me, |m| facing(m, forward, false));
            }
            // Turns horizontally towards `target` with time constant `tau` seconds
            // (e.g. `0.01f` for Knaaren dead-end 180° turnarounds in `rule[18]`,
            // `0.05f`–`0.3f` for smooth turns). Uses shortest-arc angular rotation
            // so 180° reversals never stall near zero and walk through walls.
            "ChangeSightingAccordingTime" => {
                let (target, tau) = (arg(0).vector(), arg(1).float().max(0.0));
                let dt_sec = (self.clock.delta_ms as f32 * 0.001).max(1.0 / 240.0);
                let frac = if tau <= 1e-4 { 1.0 } else { (1.0 - (-dt_sec / tau).exp()).clamp(0.0, 1.0) };
                let now = self.actors[me].sighting();
                let toward = Vec3::new(target.x, target.y, 0.0).normalize_or_zero();
                if toward != Vec3::ZERO {
                    let flat = Vec3::new(now.x, now.y, 0.0).normalize_or(toward);
                    let dot = flat.dot(toward).clamp(-1.0, 1.0);
                    let cross_z = flat.x * toward.y - flat.y * toward.x;
                    let delta = if dot < -0.9999 { std::f32::consts::PI } else { cross_z.atan2(dot) };
                    let step = delta * frac;
                    let (s, c) = step.sin_cos();
                    let rotated = Vec3::new(flat.x * c - flat.y * s, flat.x * s + flat.y * c, 0.0);
                    self.edit_transform(me, |m| facing(m, rotated, true));
                }
            }
            // Axis-pair orientation: mode 0 = (sighting, banking),
            // mode 1 = (sighting, horizon), mode 2 = (banking, sighting).
            "SetFullPersoOrientation" => {
                let (a, b, mode) = (arg(0).vector(), arg(1).vector(), arg(2).int());
                self.edit_transform(me, |m| oriented_mode(m, a, b, mode));
            }
            "SetFullPersoOrientationWithOffset" => {
                let (a, b, mode, offset) = (arg(0).vector(), arg(1).vector(), arg(2).int(), arg(3).vector());
                self.edit_transform(me, |m| {
                    let old_rot = rot_of(m);
                    let pivot_world = m.w_axis.truncate() + old_rot * offset;
                    let new_m = oriented_mode(m, a, b, mode);
                    let new_rot = rot_of(&new_m);
                    compose(new_rot, pivot_world - new_rot * offset)
                });
            }
            // objects of the level
            "SetSPOCoordinates"
            | "SetSPOCoordinatesAndMoveType1"
            | "SetSPOCoordinatesAndMoveType2"
            | "SetSPOCoordinatesAndMoveType3"
            | "SetSPOCoordinatesAndMoveType4"
            | "SetSPOCoordsAndMoveType1NoInt" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    let to = arg(1).vector();
                    if let Some(delta) = self.spo_edit(i, |m| compose(rot_of(m), to)) {
                        if name.contains("Type") {
                            self.spo_move_passengers(delta, args.get(2), args.get(3));
                        }
                    }
                }
            }
            "RotateSPOAroundX"
            | "RotateSPOAroundXType1"
            | "RotateSPOAroundXType2"
            | "RotateSPOAroundXType3"
            | "RotateSPOAroundXType4"
            | "RotateSPOAroundY"
            | "RotateSPOAroundYType1"
            | "RotateSPOAroundYType2"
            | "RotateSPOAroundYType3"
            | "RotateSPOAroundYType4"
            | "RotateSPOAroundZ"
            | "RotateSPOAroundZType1"
            | "RotateSPOAroundZType2"
            | "RotateSPOAroundZType3"
            | "RotateSPOAroundZType4" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    let axis = match name.as_bytes()[15] {
                        b'X' => Vec3::X,
                        b'Y' => Vec3::Y,
                        _ => Vec3::Z,
                    };
                    let angle = arg(1).float().to_radians();
                    if let Some(delta) = self.spo_edit(i, |m| turned(m, axis, angle)) {
                        if name.contains("Type") {
                            self.spo_move_passengers(delta, args.get(2), args.get(3));
                        }
                    }
                }
            }
            "RotateSPOAroundAxis"
            | "RotateSPOAroundAxisType1"
            | "RotateSPOAroundAxisType2"
            | "RotateSPOAroundAxisType3"
            | "RotateSPOAroundAxisType4" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    let (angle, axis) = (arg(1).float().to_radians(), arg(2).vector());
                    // the axis is given in the world's frame
                    if let Some(delta) = self.spo_edit(i, |m| turned(m, rot_of(m).transpose() * axis, angle)) {
                        if name.contains("Type") {
                            self.spo_move_passengers(delta, args.get(3), args.get(4));
                        }
                    }
                }
            }
            "ChangeSPOSighting"
            | "ChangeSPOSightingType1"
            | "ChangeSPOSightingType2"
            | "ChangeSPOSightingType3"
            | "ChangeSPOSightingType4"
            | "ChangeSPOAnySighting"
            | "ChangeSPOAnySightingType1"
            | "ChangeSPOAnySightingType2"
            | "ChangeSPOAnySightingType3"
            | "ChangeSPOAnySightingType4" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    let forward = arg(1).vector();
                    let upright = !name.contains("Any");
                    if let Some(delta) = self.spo_edit(i, |m| facing(m, forward, upright)) {
                        if name.contains("Type") {
                            self.spo_move_passengers(delta, args.get(2), args.get(3));
                        }
                    }
                }
            }
            "RotateSPOToIdentity" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    self.spo_edit(i, |m| compose(Mat3::IDENTITY, m.w_axis.truncate()));
                }
            }
            "SPO_ChangeFlag" | "SPO_SetDrawFlag" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    self.spo_flag(i, arg(1).int(), arg(2).truthy());
                }
            }
            "SPO_ChangeFlagRecursively" => {
                if let Some(i) = self.spo_arg(args, 0) {
                    self.spo_flag_recursive(i, arg(1).int(), arg(2).truthy());
                }
            }
            // the same for the character's own super object
            "ActChangeSpoFlag" => {
                if let Some(mask) = u32::try_from(arg(0).int()).ok().filter(|b| *b < 32).map(|b| 1u32 << b) {
                    let a = &mut self.actors[me];
                    if arg(1).truthy() {
                        a.spo_flags |= mask;
                    } else {
                        a.spo_flags &= !mask;
                    }
                }
            }
            // modules (animation channels / bones)
            "ActivateChannel" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    self.actors[me].hidden_channels.remove(&ch);
                }
            }
            "DeactivateChannel" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    self.actors[me].hidden_channels.insert(ch);
                }
            }
            "SetModuleAbsolutePosition" => {
                if let Ok(ch) = i16::try_from(arg(1).int()) {
                    let ov = self.actors[me].channel_overrides.entry(ch).or_default();
                    // 3rd arg (default 1) chooses absolute world position (1) vs
                    // local offset relative to the actor's animated bone pose (0,
                    // e.g. `Mic_GlobBarrelIntro` wiggling `Module(0)` by `±0.05`).
                    if args.get(2).map_or(true, Value::truthy) {
                        ov.world_position = Some(arg(0).vector());
                    } else {
                        ov.local_offset = arg(0).vector();
                    }
                    ov.propagate = true;
                }
            }
            "RelativeMoveModule" => {
                if let Ok(ch) = i16::try_from(arg(1).int()) {
                    self.actors[me].channel_overrides.entry(ch).or_default().local_offset += arg(0).vector();
                }
            }
            "RotateModuleAroundX" | "RotateModuleAroundY" | "RotateModuleAroundZ" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    let axis = match name.as_bytes()[18] {
                        b'X' => Vec3::X,
                        b'Y' => Vec3::Y,
                        _ => Vec3::Z,
                    };
                    let ang = arg(1).float().to_radians();
                    let ov = self.actors[me].channel_overrides.entry(ch).or_default();
                    ov.extra_rotation = ov.extra_rotation * Mat3::from_axis_angle(axis, ang);
                }
            }
            "RotateModuleAroundVector" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    let axis = arg(1).vector().normalize_or_zero();
                    let ang = arg(2).float().to_radians();
                    if axis != Vec3::ZERO {
                        let ov = self.actors[me].channel_overrides.entry(ch).or_default();
                        ov.extra_rotation = ov.extra_rotation * Mat3::from_axis_angle(axis, ang);
                    }
                }
            }
            "RotateModuleAroundXwithOffset" | "RotateModuleAroundYwithOffset" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    let axis = if name.as_bytes()[18] == b'X' { Vec3::X } else { Vec3::Y };
                    let ang = arg(1).float().to_radians();
                    let ov = self.actors[me].channel_overrides.entry(ch).or_default();
                    ov.extra_rotation = ov.extra_rotation * Mat3::from_axis_angle(axis, ang);
                }
            }
            "ChangeModuleSighting" => {
                if let Ok(ch) = i16::try_from(arg(1).int()) {
                    let world_space = args.get(2).map_or(true, Value::truthy);
                    let raw = arg(0).vector();
                    let fwd = if world_space { raw } else { self.actors[me].rotation() * raw };
                    let base = self.channel_transform(me, ch).unwrap_or(self.actors[me].transform);
                    let r = rot_of(&facing(&base, fwd, false));
                    self.actors[me].channel_overrides.entry(ch).or_default().world_rotation = Some(r);
                }
            }
            "SetFullModuleOrientation" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    let world_space = arg(1).truthy();
                    let (mut a, mut b, mode) = (arg(2).vector(), arg(3).vector(), arg(4).int());
                    if !world_space {
                        let actor_rot = self.actors[me].rotation();
                        a = actor_rot * a;
                        b = actor_rot * b;
                    }
                    let base = self.channel_transform(me, ch).unwrap_or(self.actors[me].transform);
                    let r = rot_of(&oriented_mode(&base, a, b, mode));
                    self.actors[me].channel_overrides.entry(ch).or_default().world_rotation = Some(r);
                }
            }
            "ZoomModule" => {
                if let Ok(ch) = i16::try_from(arg(0).int()) {
                    self.actors[me].channel_overrides.entry(ch).or_default().scale = Some(arg(1).vector());
                }
            }
            "SetPersoAtModulePosition" | "BatchSetPersoAtModulePosition" => {
                // `target.(SetPersoAtModulePosition(source, module))` (`Rayman3.exe`
                // `0x4be6b0`): copies `source`'s channel `module` world rotation and
                // position onto `me` (e.g. Globox lifting and tilting the plum-juice
                // barrel at `Module(0x3b)` during `globox.state101`, and Rayman's
                // overhead carry bone `Module(0x1c)`).
                if let (Some(source), Ok(ch)) = (self.arg_actor(args, 0), i16::try_from(arg(1).int())) {
                    if let Some(m) = self.channel_transform(source, ch) {
                        let rot = rot_of(&m);
                        self.actors[me].transform = Mat4::from_cols(
                            rot.x_axis.extend(0.0),
                            rot.y_axis.extend(0.0),
                            rot.z_axis.extend(0.0),
                            m.w_axis,
                        );
                    }
                }
            }
            "ModuleTransparentDisplay" | "SetModuleTransparency" => {}
            // the light a character carries for itself
            "ActivateInternalLight" => self.actors[me].internal_light.mode = arg(0).int(),
            "SetInternalLightParams" => {
                let l = &mut self.actors[me].internal_light;
                l.ambient = arg(0).vector();
                l.direction = arg(1).vector();
                l.color = arg(2).vector();
            }
            _ => return false,
        }
        true
    }
}
