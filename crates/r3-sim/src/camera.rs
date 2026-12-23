//! The game's camera controller (`StdCamer` and its `Cam_*` calls).
//!
//! `StdCamer` runs two parameter layers: a persistent base (`layer == 0`,
//! written by `Cam_*(0, ...)`) and a per-tick working layer (`layer == 1`,
//! lazily copied from `layer == 0` on the first `layer == 1` write or
//! `Cam_UpdatePosition` after the previous `Cam_UpdatePosition` completed —
//! matching `Rayman3.exe` `0x45fcd0` and `0x4f16b1`).
//!
//! `Cam_UpdatePosition` moves the `StdCamer` actor smoothly towards the
//! requested position and target (snapping when the `NoLinearParsing` /
//! `NoTargetParsing` flags are set) and keeps it clear of level collision
//! unless `NoObstacle` is set. During normal play the viewer's modern mouse
//! orbit camera can drive the viewport and sync back into `StdCamer` via
//! [`World::sync_camera`]; during cutscenes (`cinemascope` or scripted forced
//! shots) the viewer can follow `World::camera_view()`.

use glam::{Mat3, Mat4, Vec3};

use crate::value::Value;
use crate::world::{ActorId, World};

/// Current player-visible phase of an active Shock Rocket (`YAM_Poing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShockRocketState {
    /// Crosshair aiming mode (`YAM_Poing.rule[6]`) before launch.
    Aiming,
    /// In-flight steering (`YAM_Poing.rule[4]`), with whether speed boost is currently active.
    Flying { boosting: bool },
}

/// Active playable control mode of flying/turret ships (`Tower_30`'s
/// `Mic_mRazorFly` and `lept_15`'s `NIN_m_SpaceFight`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RazorFlyMode {
    /// Free 3D flight up and around the spire (`Mic_mRazorFly.rule[1]`).
    Flight,
    /// On-rails rear turret shooting sequence (`Mic_mRazorFly.rule[2]` / `NIN_m_SpaceFight.rule[1]`).
    Turret,
    /// Skimming along a water surface (`Mic_mRazorFly.rule[5]`).
    Skim,
    /// Free-orbit aerial bombing phase around final Reflux (`NIN_m_SpaceFight.rule[2]`).
    Bombing,
}

/// Live 3D aiming reticle data for `Tower_30`'s Armaguiddon rear turret (`Mic_mRazorFly.rule[2]`).
#[derive(Debug, Clone, Copy)]
pub struct TurretReticle {
    /// World-space aim point along the turret barrel's exact firing ray.
    pub aim_point: Vec3,
    /// World-space barrel muzzle origin where `ALW_Tower30Shoot` spawns.
    pub muzzle_point: Vec3,
    /// True when an active targetable enemy shuttle lies within the shot's hit radius.
    pub target_locked: bool,
    /// Normalized cannon recoil bloom (`0.0..=1.0`) derived from `Mic_mRazorFly`'s `Float_26`.
    pub recoil: f32,
}

/// One layer of camera constants (0 = persistent base, 1 = working frame).
#[derive(Debug, Clone, PartialEq)]
pub struct CameraParams {
    pub shift_target: Vec3,
    pub shift_pos: Vec3,
    pub dist_min: f32,
    pub dist_max: f32,
    pub bound_dist_min: f32,
    pub bound_dist_max: f32,
    pub angle_alpha: f32,
    pub angle_theta: f32,
    pub linear_speed: f32,
    pub linear_inc: f32,
    pub linear_dec: f32,
    pub angular_speed: f32,
    pub angular_inc: f32,
    pub angular_dec: f32,
    pub target_speed: f32,
    pub target_inc: f32,
    pub target_dec: f32,
    pub focal: f32,
    pub target_actor: Option<ActorId>,
    pub forced_target: Option<Vec3>,
    pub forced_position: Option<Vec3>,
    pub ref_axis: Option<(Vec3, Vec3)>,
    pub flags: u32,
}

impl Default for CameraParams {
    fn default() -> CameraParams {
        CameraParams {
            shift_target: Vec3::new(0.0, 0.0, 1.5),
            shift_pos: Vec3::ZERO,
            dist_min: 4.5,
            dist_max: 7.5,
            bound_dist_min: 2.0,
            bound_dist_max: 16.0,
            angle_alpha: 0.0,
            angle_theta: 0.25,
            linear_speed: 20.0,
            linear_inc: 10.0,
            linear_dec: 10.0,
            angular_speed: 10.0,
            angular_inc: 10.0,
            angular_dec: 10.0,
            target_speed: 20.0,
            target_inc: 10.0,
            target_dec: 10.0,
            focal: 1.0,
            target_actor: None,
            forced_target: None,
            forced_position: None,
            ref_axis: None,
            flags: 0,
        }
    }
}

pub mod cam_flags {
    pub const NO_DYNAMIC_TARGET: u32 = 1 << 0;
    pub const NO_AVERAGE_MOVE_TGT: u32 = 1 << 1;
    pub const NO_PARSE_CUT_ANGLE: u32 = 1 << 2;
    pub const NO_VISIBILITY: u32 = 1 << 3;
    pub const NO_DYN_CHANGE_THETA: u32 = 1 << 4;
    pub const NO_DYN_SPEED: u32 = 1 << 5;
    pub const NO_LINEAR_PARSING: u32 = 1 << 6;
    pub const NO_LINEAR_INERTIA: u32 = 1 << 7;
    pub const NO_ANGULAR_PARSING: u32 = 1 << 8;
    pub const NO_ANGULAR_INERTIA: u32 = 1 << 9;
    pub const NO_TARGET_PARSING: u32 = 1 << 10;
    pub const NO_TARGET_INERTIA: u32 = 1 << 11;
    pub const FIXED_ORIENTATION: u32 = 1 << 12;
    pub const NO_OBSTACLE: u32 = 1 << 13;
}

#[derive(Debug, Clone)]
pub struct CameraState {
    /// Two parameter layers: 0 = persistent base, 1 = working frame.
    pub layers: [CameraParams; 2],
    /// Global camera constants id saved by `Cam_SaveConstants` and restored by
    /// `Cam_RestoreConstants` (`Rayman3.exe` `0x4f2670`).
    pub saved_constants_id: i32,
    /// Current world-space position and look-at target after `Cam_UpdatePosition`.
    pub position: Vec3,
    pub target: Vec3,
    pub mode: i32,
    pub constants_id: i32,
    /// Whether `Cam_ForcePosition`, `Cam_ForceTarget`, or `Cam_ForceRefAxis`
    /// was active on the last update.
    pub forced_position_active: bool,
    pub forced_target_active: bool,
    pub forced_ref_axis_active: bool,
    /// Active viewer first-person look `(eye, forward)` preserved across
    /// `Cam_UpdatePosition` so look-mode targets (`NIK_mChameleon` Matuvus)
    /// always test against the player's actual mouse-aimed ray.
    pub fp_view: Option<(Vec3, Vec3)>,
    /// True once `layers[1]` has been initialized from `layers[0]` for the
    /// current camera tick (`Rayman3.exe` `[cam+0x74] & 1` in `0x45fcd0`,
    /// cleared by `Cam_UpdatePosition` at `0x4f16b1`).
    pub layer1_dirty: bool,
    /// True once `Cam_UpdatePosition` has run at least once.
    pub updated: bool,
    /// Subtle damped view-time camera shake (replaces `ODA_Director.Boolean_108`'s
    /// violent camera-flinging `Cam_ForceTarget` spikes without ever drifting or
    /// locking the real camera).
    pub shake_trauma: f32,
    pub shake_elapsed: f32,
    pub shake_duration: f32,
}

impl Default for CameraState {
    fn default() -> CameraState {
        let base = CameraParams::default();
        CameraState {
            layers: [base.clone(), base],
            saved_constants_id: 0,
            position: Vec3::ZERO,
            target: Vec3::ZERO,
            mode: 0,
            constants_id: 0,
            forced_position_active: false,
            forced_target_active: false,
            forced_ref_axis_active: false,
            fp_view: None,
            layer1_dirty: false,
            updated: false,
            shake_trauma: 0.0,
            shake_elapsed: 0.0,
            shake_duration: 0.0,
        }
    }
}

impl CameraState {
    pub(crate) fn tick_shake(&mut self, dt: f32) {
        if self.shake_duration > 0.0 && self.shake_trauma > 0.0 {
            self.shake_elapsed += dt;
            if self.shake_elapsed >= self.shake_duration {
                self.shake_trauma = 0.0;
                self.shake_elapsed = 0.0;
                self.shake_duration = 0.0;
            }
        }
    }
    fn layer_index(v: i32) -> usize {
        if v == 0 { 0 } else { 1 }
    }

    /// Reads the effective parameters for layer `idx` (0 or 1). When `idx == 1`
    /// has not been written since the last `Cam_UpdatePosition`, its effective
    /// state is the persistent base `layers[0]` (`Rayman3.exe` `0x45fcd0`).
    pub fn layer(&self, idx: i32) -> &CameraParams {
        if idx != 0 && !self.layer1_dirty {
            &self.layers[0]
        } else {
            &self.layers[Self::layer_index(idx)]
        }
    }

    /// Initializes the per-tick working layer (`layers[1]`) from the persistent
    /// base layer (`layers[0]`) on the first `layer == 1` write or
    /// `Cam_UpdatePosition` after the previous `Cam_UpdatePosition` completed
    /// (matching `Rayman3.exe` `0x45fcd0`).
    fn ensure_layer1(&mut self) {
        if !self.layer1_dirty {
            self.layers[1] = self.layers[0].clone();
            self.layer1_dirty = true;
        }
    }

    /// Applies `f` to the per-tick working layer (`idx == 1`, copying from
    /// `layers[0]` first if needed) or persistently to both `layers[0]` and
    /// `layers[1]` (`idx != 1`), matching `Rayman3.exe` `0x4cef10` / `0x4f1d61`.
    fn modify_layer(&mut self, idx: i32, mut f: impl FnMut(&mut CameraParams)) {
        if idx == 1 {
            self.ensure_layer1();
            f(&mut self.layers[1]);
        } else {
            f(&mut self.layers[0]);
            f(&mut self.layers[1]);
        }
    }

    /// True while a script is forcing the camera position or target during a
    /// cutscene or fixed-camera shot.
    pub fn is_forced(&self) -> bool {
        self.updated && (self.forced_position_active || self.forced_target_active)
    }
}

/// Builds a character-style transform at `pos` looking toward `target` (forward
/// is −Y, up is +Z).
fn look_transform(pos: Vec3, target: Vec3) -> Mat4 {
    let forward = (target - pos).normalize_or(Vec3::Y);
    let y = -forward;
    let x = y.cross(Vec3::Z).normalize_or(Vec3::X);
    let z = x.cross(y).normalize_or(Vec3::Z);
    let mut m = Mat4::from_mat3(Mat3::from_cols(x, y, z));
    m.w_axis = pos.extend(1.0);
    m
}

impl World {
    /// Syncs the viewer's camera into the `StdCamer` actor (for normal orbit
    /// play where the player controls the camera directly, so targeting rays
    /// and lock-on indicators see the real camera position and look direction).
    pub fn sync_camera(&mut self, position: Vec3, forward: Vec3) {
        let forward = forward.normalize_or(Vec3::X);
        self.camera.position = position;
        self.camera.target = position + forward * 5.0;
        if let Some(a) = self.find("StdCamer") {
            let m = look_transform(position, position + forward);
            self.actors[a].transform = m;
            self.actors[a].prev_transform = m;
        }
    }

    /// Activates or clears viewer first-person look mode (`StdCamer` mode 1)
    /// while preserving the player's actual mouse-aimed `(eye, forward)` and
    /// zoom across `Cam_UpdatePosition` so Matuvus (`NIK_mChameleon`) and other
    /// look-mode targets see the exact camera ray.
    pub fn set_first_person_look(&mut self, view: Option<(Vec3, Vec3, f32)>) {
        match view {
            Some((eye, forward, zoom)) => {
                let forward = forward.normalize_or(Vec3::X);
                self.camera.mode = 1;
                self.camera.fp_view = Some((eye, forward));
                self.camera.position = eye;
                self.camera.target = eye + forward * 5.0;
                if let Some(a) = self.find("StdCamer") {
                    let m = look_transform(eye, eye + forward);
                    self.actors[a].transform = m;
                    self.actors[a].prev_transform = m;
                }
                self.sync_first_person_zoom(zoom);
            }
            None => {
                let was_fp = self.camera.fp_view.take().is_some();
                if was_fp && self.camera.mode == 1 {
                    self.camera.mode = 0;
                }
            }
        }
    }

    /// Returns the active Shock Rocket's player-facing phase (`Aiming` or `Flying`), if any.
    pub fn shock_rocket_state(&self) -> Option<ShockRocketState> {
        let rid = self.shock_rocket_actor()?;
        let rule_idx = self.actors[rid]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index);
        match rule_idx {
            Some(6) => Some(ShockRocketState::Aiming),
            Some(4) => {
                let shoot_held = self.input.pad_buttons.contains(&15) || self.input.mouse_buttons.contains(&0);
                let launch_ms = self.actors[rid]
                    .mind
                    .as_ref()
                    .and_then(|m| m.vars.get(17))
                    .map_or(0, Value::int)
                    .max(0) as u32;
                let elapsed_ms = self.clock.time_ms.saturating_sub(launch_ms);
                let boosting = shoot_held && (self.shock_rocket_boost_armed || elapsed_ms >= 160);
                Some(ShockRocketState::Flying { boosting })
            }
            _ => None,
        }
    }

    /// Active Shock Rocket actor (`ALW_Poing_I2` / `YAM_Poing` with `Boolean_3 == true`
    /// while active, visible, and awake), covering both the campaign Shock Rocket
    /// powerup (`YLT_RaymanModel` sets `Boolean_132 = 1`) and the `snipe_00` Rocket
    /// minigame (`Levelsnipe_00` spawns `ALW_Poing_I2` directly with `Boolean_3 = 1`).
    pub fn shock_rocket_actor(&self) -> Option<ActorId> {
        let is_active_rocket = |a: &crate::world::Actor| {
            a.active
                && !a.template
                && a.visible()
                && (a.custom_bits & crate::world::custom_bits::NO_AI == 0)
                && a.model.as_deref() == Some("YAM_Poing")
                && a.mind.as_ref().and_then(|m| m.vars.get(3)).is_some_and(Value::truthy)
        };
        if let Some(t) = self.camera.layers[1].target_actor {
            if self.actors.get(t).is_some_and(is_active_rocket) {
                return Some(t);
            }
        }
        self.actors.iter().position(is_active_rocket)
    }

    /// Steers an active Shock Rocket directly from raw mouse motion (`dx` right,
    /// `dy` down — non-inverted: left steers left, right steers right, up steers up,
    /// down steers down) while keeping the rocket upright (zero roll).
    pub fn steer_shock_rocket(&mut self, dx: f32, dy: f32) -> bool {
        let Some(rocket_id) = self.shock_rocket_actor() else {
            return false;
        };
        // In `snipe_00`, `Levelsnipe_00` locks player input via `Rayman.Int_4 = 1`
        // during the pre-game title/instructions screen before gameplay starts.
        if let Some(main) = self.main_actor {
            let mind = self.actors[main].mind.as_ref();
            let input_locked = mind.and_then(|m| m.vars.get(4)).is_some_and(|v| v.int() > 0);
            let campaign_rocket = mind.and_then(|m| m.vars.get(132)).is_some_and(Value::truthy);
            if input_locked && !campaign_rocket {
                return true;
            }
        }
        if dx == 0.0 && dy == 0.0 {
            return true;
        }
        const ROCKET_MOUSE_SENS: f32 = 0.0024;
        let actor = &mut self.actors[rocket_id];
        let sighting = actor.sighting().normalize_or(Vec3::Y);
        let yaw = sighting.y.atan2(sighting.x) - dx * ROCKET_MOUSE_SENS;
        let pitch = (sighting.z.clamp(-0.98, 0.98).asin() - dy * ROCKET_MOUSE_SENS).clamp(-1.25, 1.25);
        let new_sight = Vec3::new(pitch.cos() * yaw.cos(), pitch.cos() * yaw.sin(), pitch.sin());
        let y = -new_sight;
        let x = y.cross(Vec3::Z).normalize_or(Vec3::X);
        let z = x.cross(y).normalize_or(Vec3::Z);
        let mut m = Mat4::from_mat3(Mat3::from_cols(x, y, z));
        m.w_axis = actor.position().extend(1.0);
        actor.transform = m;
        true
    }

    /// Triggers a subtle damped view-time camera shake (used in place of
    /// `ODA_Director.Boolean_108`'s destructive `StdCamer` flinging).
    pub fn trigger_camera_shake(&mut self, trauma: f32, duration: f32) {
        let t = trauma.clamp(0.0, 1.0);
        let d = duration.clamp(0.15, 0.85);
        if t >= self.camera.shake_trauma * 0.5 || self.camera.shake_duration <= 0.0 {
            self.camera.shake_trauma = self.camera.shake_trauma.max(t);
            self.camera.shake_elapsed = 0.0;
            self.camera.shake_duration = self.camera.shake_duration.max(d);
        }
    }

    /// Current non-destructive render-time camera shake `(world_offset, yaw_rad, pitch_rad)`.
    /// Strictly zero when no shake is active, and smoothly decays to zero within `< 0.85s`
    /// without ever modifying `StdCamer` or orbit angles.
    pub fn camera_shake_offset(&self) -> (Vec3, f32, f32) {
        let dur = self.camera.shake_duration;
        if dur <= 0.0 || self.camera.shake_trauma <= 0.001 || self.camera.shake_elapsed >= dur {
            return (Vec3::ZERO, 0.0, 0.0);
        }
        let u = (self.camera.shake_elapsed / dur).clamp(0.0, 1.0);
        let env = (1.0 - u) * (1.0 - u) * self.camera.shake_trauma;
        let t = self.camera.shake_elapsed;
        let pos_amp = 0.24 * env;
        let ang_amp = 0.0085 * env; // ~0.49 deg max micro-tremor
        let off = Vec3::new(
            (t * 41.0).sin() * 0.65 + (t * 67.0 + 1.3).cos() * 0.35,
            (t * 47.0 + 0.7).cos() * 0.65 + (t * 73.0).sin() * 0.35,
            (t * 53.0 + 2.1).sin() * 0.75 + (t * 29.0).cos() * 0.25,
        ) * pos_amp;
        let dyaw = ((t * 37.0 + 0.4).sin() * 0.7 + (t * 61.0).cos() * 0.3) * ang_amp;
        let dpitch = ((t * 43.0 + 1.7).cos() * 0.7 + (t * 71.0).sin() * 0.3) * ang_amp;
        (off, dyaw, dpitch)
    }

    /// Active playable ship actor (`Tower_30` `Mic_mRazorFly` or `lept_15` `NIN_m_SpaceFight`), if any.
    pub fn razorfly_mode(&self) -> Option<RazorFlyMode> {
        self.razorfly_actor().map(|(_, mode)| mode)
    }

    /// Computes the exact 3D aiming reticle for `Tower_30`'s Armaguiddon rear
    /// turret (`Mic_mRazorFly.rule[2]`), `lept_15`'s final-fight flying turret
    /// (`NIN_m_SpaceFight.rule[1]`), and `lept_15`'s aerial bombing ground
    /// marker (`NIN_m_SpaceFight.rule[2]`).
    pub fn turret_reticle(&self) -> Option<TurretReticle> {
        let (rf_id, mode) = self.razorfly_actor()?;
        let actor = &self.actors[rf_id];
        let mind = actor.mind.as_ref()?;
        let is_space_fight = actor
            .model
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_SpaceFight"));

        if mode == RazorFlyMode::Bombing && is_space_fight {
            // `NIN_m_SpaceFight.rule[2]`: live ground bombing drop point `Vector_40`
            // (distance `Float_39` ramps `30..45` while charging a bomb).
            let aim_point = mind
                .vars
                .get(40)
                .map(Value::vector)
                .filter(|v| v.length_squared() > 1e-3)?;
            let muzzle_point = actor.position();
            let charge = mind
                .vars
                .get(39)
                .map_or(0.0, |v| ((v.float() - 30.0) / 15.0).clamp(0.0, 1.0));
            let target_locked = self.actors.iter().enumerate().any(|(idx, a)| {
                if idx == rf_id || !a.active || a.template {
                    return false;
                }
                let model = a.model.as_deref().unwrap_or("");
                let is_mine = model.eq_ignore_ascii_case("NIN_m_Mine_Lept15");
                if !is_mine && !a.visible() {
                    return false;
                }
                let is_target = is_mine
                    || model.eq_ignore_ascii_case("NIN_m_SniperLept_15")
                    || model.eq_ignore_ascii_case("NIN_m_RefluxLept15");
                if !is_target {
                    return false;
                }
                let d = a.position() - aim_point;
                Vec3::new(d.x, d.y, 0.0).length() <= 14.0
            });
            return Some(TurretReticle {
                aim_point,
                muzzle_point,
                target_locked,
                recoil: charge,
            });
        }

        if mode != RazorFlyMode::Turret {
            return None;
        }
        // Use the un-recoiled animation pivot for `Module(0x3d)` so barrel kick
        // (`SetModuleAbsolutePosition(..., +sight * recoil)`) never causes
        // vertical parallax jumps relative to `StdCamer`.
        let module_xform = self.channel_transform(rf_id, 0x3d);
        let module_pos = self
            .channel_base_position(rf_id, 0x3d)
            .or_else(|| module_xform.map(|m| m.w_axis.truncate()))
            .unwrap_or_else(|| actor.position());

        let (sight_var, recoil_var) = if is_space_fight { (25usize, 17usize) } else { (32usize, 26usize) };
        let raw_sight = mind
            .vars
            .get(sight_var)
            .map(Value::vector)
            .filter(|v| v.length_squared() > 1e-4)
            .unwrap_or_else(|| {
                module_xform.map_or(actor.sighting(), |m| -Mat3::from_mat4(m).y_axis)
            });
        let sight = raw_sight.normalize_or(actor.sighting());
        let fire_dir = (-sight).normalize_or(-actor.sighting());
        let muzzle_point = module_pos - sight * 0.7;

        let (default_range, target_locked) = if is_space_fight {
            // `ALW_m_Shoot_Last_10.rule[1]` hits:
            // - Flying/orbiting mines (`NIN_m_Mine_Lept15`, extended custom bit `268435456`, r ~ 3.5u)
            // - Reflux's shield (`NIN_m_RefLept15_Shield` when bit 33 set, center `pos + (0,0,7)`, r ~ 6u)
            // - Reflux's crystal back weak spot (`NIN_m_RefluxLept15` `Module(0x25)` when shield down, r ~ 8.5u)
            const MINE_EXT_MASK: u64 = 268_435_456u64 << 32;
            const SHIELD_BIT_33: u64 = 1u64 << 32;
            let shield_up = self.actors.iter().any(|a| {
                a.active
                    && a.model
                        .as_deref()
                        .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_RefLept15_Shield"))
                    && (a.custom_bits & SHIELD_BIT_33) != 0
            });
            let mut locked = false;
            for (idx, a) in self.actors.iter().enumerate() {
                if idx == rf_id || !a.active || a.template {
                    continue;
                }
                let model = a.model.as_deref().unwrap_or("");
                // `NIN_m_Mine_Lept15` hides its own actor body (`ActChangeSpoFlag(1, 1)`)
                // and displays via `SuperObject_1`, so never gate mines on `a.visible()`.
                let is_mine = (a.custom_bits & MINE_EXT_MASK) != 0 || model.eq_ignore_ascii_case("NIN_m_Mine_Lept15");
                if !is_mine && !a.visible() {
                    continue;
                }
                let target_spec: Option<(Vec3, f32, f32)> = if is_mine {
                    Some((a.position(), 4.2, 110.0))
                } else if shield_up && model.eq_ignore_ascii_case("NIN_m_RefLept15_Shield") {
                    Some((a.position() + Vec3::Z * 7.0, 6.8, 130.0))
                } else if !shield_up && model.eq_ignore_ascii_case("NIN_m_RefluxLept15") {
                    let wp = self
                        .channel_base_position(idx, 0x25)
                        .unwrap_or_else(|| a.position() + Vec3::Z * 12.0);
                    Some((wp, 9.2, 140.0))
                } else {
                    None
                };
                if let Some((tpos, hit_r, max_r)) = target_spec {
                    let to_t = tpos - muzzle_point;
                    let along = to_t.dot(fire_dir);
                    if (1.5..=max_r).contains(&along) {
                        let perp = (to_t - fire_dir * along).length();
                        if perp <= hit_r {
                            locked = true;
                            break;
                        }
                    }
                }
            }
            (38.0, locked)
        } else {
            // `ALW_Tower30Shoot.rule[1]` checks `PersoLePlusProcheExtended(16384)` within 2.0 units
            // over a 200 ms flight at 0.06 u/ms (12.0 units max range).
            const TARGET_EXT_MASK: u64 = 16384u64 << 32;
            const HIT_RADIUS: f32 = 2.0;
            const MAX_RANGE: f32 = 14.0;
            let mut locked = false;
            for (idx, a) in self.actors.iter().enumerate() {
                if idx == rf_id || !a.active || !a.visible() || (a.custom_bits & TARGET_EXT_MASK) == 0 {
                    continue;
                }
                let to_enemy = a.position() - muzzle_point;
                let along = to_enemy.dot(fire_dir);
                if !(0.5..=MAX_RANGE).contains(&along) {
                    continue;
                }
                let perp = (to_enemy - fire_dir * along).length();
                if perp <= HIT_RADIUS {
                    locked = true;
                    break;
                }
            }
            (6.5, locked)
        };

        // Keep `aim_point` at a consistent convergence distance so passing targets
        // crossing the hit cone never yank the reticle via barrel-to-camera parallax.
        let recoil = mind
            .vars
            .get(recoil_var)
            .map_or(0.0, |v| (v.float() / 0.5).clamp(0.0, 1.0));

        Some(TurretReticle {
            aim_point: muzzle_point + fire_dir * default_range,
            muzzle_point,
            target_locked,
            recoil,
        })
    }

    fn razorfly_actor(&self) -> Option<(ActorId, RazorFlyMode)> {
        if self.cinemascope || self.cine.active_camera.is_some() {
            return None;
        }
        let main = self.main_actor?;
        let actor = &self.actors[main];
        if !actor.active || actor.custom_bits & crate::world::custom_bits::NO_AI != 0 {
            return None;
        }
        let model = actor.model.as_deref()?;
        let rule_idx = actor
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index)?;
        let mode = if model.eq_ignore_ascii_case("Mic_mRazorFly") {
            match rule_idx {
                1 => RazorFlyMode::Flight,
                2 => RazorFlyMode::Turret,
                5 => RazorFlyMode::Skim,
                _ => return None,
            }
        } else if model.eq_ignore_ascii_case("NIN_m_SpaceFight") {
            match rule_idx {
                1 => RazorFlyMode::Turret,
                2 => RazorFlyMode::Bombing,
                _ => return None,
            }
        } else {
            return None;
        };
        Some((main, mode))
    }

    /// Steers `Tower_30`'s Armaguiddon ship (`Mic_mRazorFly`) directly from raw
    /// mouse motion + stick/WASD (`dx` right, `dy` down — strictly non-inverted:
    /// left = left, right = right, up = up, down = down).
    ///
    /// - In `Flight` (`rule[1]`): gimbal-lock-free local yaw/pitch (so climbing
    ///   straight up the vertical chimney works smoothly) plus gentle horizon
    ///   auto-leveling whenever flying away from vertical so the ship never rolls
    ///   sideways or upside-down.
    /// - In `Turret` (`rule[2]`): directly aims turret angles `Float_27` / `Float_28`
    ///   with non-inverted mouse/stick control.
    /// - In `Skim` (`rule[5]`): smoothly turns across the water surface.
    pub fn steer_razorfly(&mut self, dx: f32, dy: f32, dt: f32) -> bool {
        let Some((rf_id, mode)) = self.razorfly_actor() else {
            return false;
        };
        const FLIGHT_MOUSE_SENS: f32 = 0.0024;
        const TURRET_MOUSE_SENS: f32 = 0.085;
        match mode {
            RazorFlyMode::Flight => {
                // Clear `macro@0x64ac68`'s `-1` throttle-release latch so holding
                // Space (Jump) immediately accelerates even if held across a
                // cutscene skip or turret transition.
                if let Some(mind) = self.actors[rf_id].mind.as_mut() {
                    if mind.vars.get(29).is_some_and(|v| v.int() == -1) {
                        mind.vars[29] = Value::Int(0);
                    }
                }
                let actor = &mut self.actors[rf_id];
                let rot = actor.rotation();
                let mut fwd = (-rot.y_axis).normalize_or(Vec3::Y);
                let mut up = rot.z_axis.normalize_or(Vec3::Z);
                let mut right = (-rot.x_axis).normalize_or(fwd.cross(up).normalize_or(Vec3::X));

                if dx != 0.0 || dy != 0.0 {
                    let yaw_angle = (-dx * FLIGHT_MOUSE_SENS).clamp(-0.6, 0.6);
                    let pitch_angle = (-dy * FLIGHT_MOUSE_SENS).clamp(-0.6, 0.6);
                    let q_yaw = glam::Quat::from_axis_angle(up, yaw_angle);
                    fwd = (q_yaw * fwd).normalize_or(fwd);
                    right = (q_yaw * right).normalize_or(right);
                    let q_pitch = glam::Quat::from_axis_angle(right, pitch_angle);
                    fwd = (q_pitch * fwd).normalize_or(fwd);
                    up = (q_pitch * up).normalize_or(up);
                }
                // Gently level the horizon toward world +Z whenever not flying
                // straight up/down the vertical chimney (`|fwd.z| < 0.96`).
                let horiz = (1.0 - fwd.z * fwd.z).max(0.0).sqrt();
                if horiz > 0.25 && dt > 0.0 {
                    let world_up = (Vec3::Z - fwd * fwd.z) / horiz;
                    let cos_r = up.dot(world_up).clamp(-1.0, 1.0);
                    let sin_r = up.cross(world_up).dot(fwd);
                    let roll_err = sin_r.atan2(cos_r);
                    let level_weight = ((horiz - 0.25) / 0.50).clamp(0.0, 1.0);
                    let step = roll_err * (1.0 - (-3.5 * level_weight * dt).exp());
                    let q_roll = glam::Quat::from_axis_angle(fwd, step);
                    up = (q_roll * up).normalize_or(up);
                }
                let y = -fwd.normalize_or(Vec3::NEG_Y);
                let x = y.cross(up).normalize_or(Vec3::NEG_X);
                let z = x.cross(y).normalize_or(Vec3::Z);
                let mut m = Mat4::from_mat3(Mat3::from_cols(x, y, z));
                m.w_axis = actor.position().extend(1.0);
                actor.transform = m;
            }
            RazorFlyMode::Turret => {
                if dx != 0.0 || dy != 0.0 {
                    let is_space_fight = self.actors[rf_id]
                        .model
                        .as_deref()
                        .is_some_and(|m| m.eq_ignore_ascii_case("NIN_m_SpaceFight"));
                    let (yaw_var, pitch_var, pitch_min) = if is_space_fight {
                        (18usize, 19usize, -15.0f32)
                    } else {
                        (27usize, 28usize, -32.0f32)
                    };
                    if let Some(mind) = self.actors[rf_id].mind.as_mut() {
                        if let Some(fyaw) = mind.vars.get_mut(yaw_var) {
                            let next = (fyaw.float() + dx * TURRET_MOUSE_SENS).clamp(-32.0, 32.0);
                            *fyaw = Value::Float(next);
                        }
                        if let Some(fpitch) = mind.vars.get_mut(pitch_var) {
                            let next = (fpitch.float() + dy * TURRET_MOUSE_SENS).clamp(pitch_min, 15.0);
                            *fpitch = Value::Float(next);
                        }
                    }
                }
            }
            RazorFlyMode::Bombing => {
                // `NIN_m_SpaceFight.rule[2]` drives orbital circling & bomb drop directly via `PadGlobalVector`.
            }
            RazorFlyMode::Skim => {
                if dx != 0.0 {
                    let actor = &mut self.actors[rf_id];
                    let yaw_angle = (-dx * FLIGHT_MOUSE_SENS).clamp(-0.6, 0.6);
                    let q = glam::Quat::from_axis_angle(Vec3::Z, yaw_angle);
                    let rot = actor.rotation();
                    let fwd = (q * (-rot.y_axis)).normalize_or(Vec3::Y);
                    let y = -fwd;
                    let x = y.cross(Vec3::Z).normalize_or(Vec3::NEG_X);
                    let z = x.cross(y).normalize_or(Vec3::Z);
                    let mut m = Mat4::from_mat3(Mat3::from_cols(x, y, z));
                    m.w_axis = actor.position().extend(1.0);
                    actor.transform = m;
                }
            }
        }
        true
    }

    /// Orients the player character toward horizontal direction `dir` (used when
    /// holding right-click so Rayman immediately faces where the camera looks).
    pub fn orient_player_to(&mut self, dir: Vec3, dt: f32) {
        let Some(main) = self.main_actor else { return };
        let actor = &self.actors[main];
        if !actor.active || !self.awake(main) {
            return;
        }
        let locked = actor.mind.as_ref().and_then(|m| m.vars.get(4)).is_some_and(|v| v.int() > 0);
        if locked {
            return;
        }
        let flat = Vec3::new(dir.x, dir.y, 0.0);
        if flat.length_squared() < 1e-4 {
            return;
        }
        let step = (24.0 * dt).max(0.45);
        let m = &mut self.actors[main].transform;
        *m = crate::dynamics::turn_toward(*m, flat, step);
    }

    /// Syncs the viewer's mouse-wheel first-person zoom (`1.0..=10.0`) into
    /// `StdCamer`'s focal variable (`Float_122`) and `JffTxt` zoom indicator
    /// (slot 5) so the zoom bar and `x1..x10` slider move smoothly with the wheel.
    pub fn sync_first_person_zoom(&mut self, zoom: f32) {
        let zoom = zoom.clamp(1.0, 10.0);
        let t = (zoom - 1.0) / 9.0;
        let focal = 1.3 - t * 1.1;
        if let Some(cam_id) = self.find("StdCamer") {
            if let Some(mind) = self.actors[cam_id].mind.as_mut() {
                if let Some(slot) = mind.vars.get_mut(122) {
                    *slot = Value::Float(focal);
                }
            }
        }
        if let Some(txt) = self.game_flow.texts.get_mut(&5) {
            txt.pos[0] = 371.0 + (1.3 - focal) * 160.0;
            txt.text = if (zoom - zoom.round()).abs() < 0.05 {
                format!("x{}", zoom.round() as i32)
            } else {
                format!("x{zoom:.1}")
            };
        }
    }

    /// True when an active bossfight actor is present, awake, and within arena
    /// combat range of the player (prevents distant bosses like `Swamp_60`'s
    /// `SET_mBego_I2` from making entrance/hallway `ODA_GenCamera`s hijack the
    /// free orbit camera 400 units away on the swamp mushrooms or in the cellar).
    fn has_active_boss(&self) -> bool {
        const BOSS_MODELS: &[(&str, f32)] = &[
            ("SET_mCeloche", 95.0),
            ("SET_mBego", 38.0),
            ("NIN_m_Razoff", 75.0),
            ("NIN_m_RazoffFinal", 85.0),
            ("LAU_mMastercagSnipe", 75.0),
            ("LAU_mRefluxPremier", 85.0),
            ("YAM_mRefluxTow40", 95.0),
            ("NIN_m_RefluxLept15", 110.0),
            ("NIN_m_SpaceFight", 140.0),
            ("NIN_m_Hrolk", 85.0),
        ];
        let main_pos = self.main_actor.map(|id| self.actors[id].position());
        self.actors.iter().any(|a| {
            if !a.active || a.template || (a.custom_bits & crate::world::custom_bits::NO_AI) != 0 {
                return false;
            }
            let Some(&(_, max_range)) = a
                .model
                .as_deref()
                .and_then(|m| BOSS_MODELS.iter().find(|&&(b, _)| m.eq_ignore_ascii_case(b)))
            else {
                return false;
            };
            main_pos.is_none_or(|p| a.position().distance(p) <= max_range)
        })
    }

    /// True when a bossfight or arena combat camera is driving `StdCamer`:
    /// - Bespoke boss camera controllers in `StdCam.rule[1]` (`UByte_64 == 17`,
    ///   e.g. `swamp_60` Bégoniax `SET_mCamManagerSw60`, `swamp_50` Razoff,
    ///   `lept_15` Final Reflux, `moor_60` RayKart) or forcing `StdCamer`
    ///   overrides (`Boolean_29 && Boolean_30` or `Boolean_25` + forced pos &
    ///   target, e.g. `swamp_51` Razoff Basement, `knaar_60` Reflux 1,
    ///   `tower_40` Reflux 2);
    /// - `ODA_Director`-driven forced boss/combat `ODA_GenCamera`s
    ///   (`ODA_Director.Boolean_123 == true`) that either frame a live
    ///   secondary combat actor (`Perso_4`, e.g. `moor_19` Céloche
    ///   `SET_ODA_GenCamera_CamFight2`, `fact_55` `OLP_GenCam_Hrolk`,
    ///   `moor_30` `YAM_CamFinalVague1`), carry a boss/fight/arena camera
    ///   name, or run while a boss actor is awake nearby (`wood_50` Master Kaag,
    ///   `tower_40` Reflux 2 phase cameras, `knaar_70`, etc.).
    pub fn is_boss_camera_active(&self) -> bool {
        if !self.camera.updated {
            return false;
        }
        let cam_driven = self.camera.is_forced() || self.camera.forced_ref_axis_active;
        if !cam_driven {
            return false;
        }
        // Reject stale faraway forced camera coordinates (e.g. a 1-frame
        // `StdCamer` exit snap 330u away in `Swamp_60`) during non-cinemascope play.
        if self.camera.forced_position_active {
            if let Some(main_id) = self.main_actor {
                let forced_pos = self.camera.layers[1]
                    .forced_position
                    .or(self.camera.layers[0].forced_position)
                    .unwrap_or(self.camera.position);
                if forced_pos.distance(self.actors[main_id].position()) > 90.0 {
                    return false;
                }
            }
        }
        let oda_id = self.find("ODA_Director");
        let oda_mind = oda_id.and_then(|id| self.actors[id].mind.as_ref());
        let oda_forced = oda_mind.and_then(|m| m.vars.get(123)).is_some_and(Value::truthy);

        if !oda_forced {
            // Regular corridor waypoint/rail cameras (`ODA_Director.rule[3]` /
            // `rule[6]`) also put `StdCamer` into `rule[1]` (`UByte_64 == 17`,
            // `Boolean_29 && Boolean_30`) with `Cam_ForcePosition` only (never
            // forcing target) and flicker `ODA_Director.Boolean_123` off at
            // waypoint boundaries (e.g. `Wood_50` tunnel & exit hill). Never let
            // them hijack free orbit when no boss is active nearby.
            let oda_in_corridor = oda_mind
                .and_then(|m| m.rule)
                .and_then(|r| self.ai.behavior_ref(r))
                .is_some_and(|b| !b.reflex && matches!(b.index, 3 | 6));
            let has_boss = self.has_active_boss();
            if oda_in_corridor && !has_boss {
                return false;
            }
            let both_forced = self.camera.forced_position_active && self.camera.forced_target_active;
            if let Some(cam_id) = self.find("StdCamer") {
                if let Some(mind) = self.actors[cam_id].mind.as_ref() {
                    let cam_mode = mind.vars.get(64).map_or(0, Value::int);
                    let b25 = mind.vars.get(25).is_some_and(Value::truthy);
                    let b29 = mind.vars.get(29).is_some_and(Value::truthy);
                    let b30 = mind.vars.get(30).is_some_and(Value::truthy);
                    if cam_mode == 17 && (both_forced || (self.camera.is_forced() && has_boss)) {
                        return true;
                    }
                    if b29 && b30 && (both_forced || has_boss) {
                        return true;
                    }
                    if b25 && both_forced {
                        return true;
                    }
                }
            }
            return false;
        }

        // `ODA_Director` is actively driving a forced `ODA_GenCamera` (`Perso_13`).
        // Require an actual forced position or target (never `StdCam.rule[2]`'s
        // normal follow-cam `Cam_ForceRefAxis`, which otherwise hijacks free
        // swimming in `moor_19` and turns the camera toward arena walls).
        if !self.camera.is_forced() {
            return false;
        }
        if let Some(cam_id) = self.find("StdCamer") {
            let in_normal_follow = self.actors[cam_id]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| self.ai.behavior_ref(r))
                .is_some_and(|r| !r.reflex && r.index == 2);
            if in_normal_follow {
                return false;
            }
        }
        let gen_cam = oda_mind
            .and_then(|m| m.vars.get(13))
            .and_then(Value::ptr)
            .and_then(|p| self.by_data.get(&p).copied())
            .and_then(|id| self.actors.get(id));
        if let Some(cam) = gen_cam {
            // Dual-target combat camera (`Perso_4` = boss/enemy actor).
            let has_secondary_target = cam
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(4))
                .and_then(Value::ptr)
                .and_then(|p| self.by_data.get(&p).copied())
                .and_then(|id| self.actors.get(id))
                .is_some_and(|t| t.active);
            if has_secondary_target {
                return true;
            }
            let lower = cam.name.to_ascii_lowercase();
            if ["fight", "boss", "phase", "arene", "hrolk", "celoche", "reflux", "razoff", "vague"]
                .iter()
                .any(|kw| lower.contains(kw))
            {
                return true;
            }
        }
        self.has_active_boss()
    }

    /// Clears any camera target actor reference pointing to `actor` (e.g. when
    /// `KillPerso` ends an always-pool Shock Rocket fist so the next normal
    /// punch reusing that slot does not hijack the camera).
    pub(crate) fn clear_camera_target_if(&mut self, actor: ActorId) {
        if self.camera.layers[0].target_actor == Some(actor) {
            self.camera.layers[0].target_actor = None;
        }
        if self.camera.layers[1].target_actor == Some(actor) {
            self.camera.layers[1].target_actor = None;
        }
    }

    /// True when `actor` is a `YAM_Poing` fist that is NOT currently flying as
    /// a player-guided Shock Rocket (`Boolean_3 == false`). Normal thrown fists
    /// must never hijack the camera even if a stale `Cam_ChangeTgtPerso` from a
    /// previous Shock Rocket left the fist's always-pool slot targeted.
    fn is_non_rocket_fist(&self, actor: ActorId) -> bool {
        let Some(a) = self.actors.get(actor) else {
            return false;
        };
        let is_poing = a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YAM_Poing"));
        if !is_poing {
            return false;
        }
        let is_rocket = a.mind.as_ref().and_then(|m| m.vars.get(3)).is_some_and(Value::truthy);
        !is_rocket
    }

    /// True when `StdCamer` is in its own first-person Look Mode behavior
    /// (`StdCam.rule[9]`), which increments `Rayman.UByte_4` by 1 to keep Rayman
    /// standing still while the player looks around.
    fn is_stdcam_look_mode(&self) -> bool {
        let Some(c) = self.find("StdCamer") else { return false };
        let cam = &self.actors[c];
        if !cam.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("StdCam")) {
            return false;
        }
        cam.mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| self.ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && b.index == 9)
    }

    /// True when `actor` (`Rayman`) has an external input lock (`UByte_4 > 0`)
    /// beyond the +1 lock held by `StdCam.rule[9]` during first-person Look Mode.
    pub(crate) fn is_externally_input_locked(&self, actor: &crate::world::Actor) -> bool {
        let own_look_lock = i32::from(self.is_stdcam_look_mode());
        actor.mind.as_ref().and_then(|m| m.vars.get(4)).is_some_and(|v| v.int() > own_look_lock)
    }

    /// True when the camera is under cutscene, cutaway, Shock Rocket, bossfight,
    /// or auto-flight control (`cinemascope`, an active `StartCine`, `StdCamer`
    /// `NO_AI`, a non-Rayman main actor, a scripted cutaway targeting another
    /// actor like Bégoniax's exit, an active Shock Rocket, or a bossfight
    /// camera).
    ///
    /// Regular platforming camera triggers (`ODA_GenCamera` setting
    /// `forced_position` without a bossfight or secondary combat target) do NOT
    /// lock the free orbit camera into fixed-angle tank controls.
    pub fn is_camera_scripted(&self) -> bool {
        if self.cinemascope || self.cine.active_camera.is_some() {
            return true;
        }
        if self.shock_rocket_actor().is_some() {
            return true;
        }
        if self.is_boss_camera_active() {
            return true;
        }
        if let Some(a) = self.main_actor {
            let actor = &self.actors[a];
            let is_rayman = actor.name.eq_ignore_ascii_case("Rayman")
                || actor.family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("Rayman"));
            if !is_rayman {
                return true;
            }
            // Non-cinemascope scripted cutaway targeting another actor (e.g.
            // `SET_GenCamera_Exit0` following Bégoniax fleeing out the arena gate).
            if let Some(tgt) = self.camera.layers[1].target_actor {
                if tgt != a && self.actors.get(tgt).is_some_and(|t| t.active) && !self.is_non_rocket_fist(tgt) {
                    return true;
                }
            }
            // Scripted cutaway where Rayman's input is locked (`UByte_4 > 0`)
            // while a camera script forces position/target. Ignore the +1 lock
            // held by `StdCam.rule[9]` itself during first-person Look Mode.
            if self.is_externally_input_locked(actor) && self.camera.is_forced() {
                return true;
            }
        }
        self.find("StdCamer")
            .is_some_and(|a| self.actors[a].custom_bits & crate::world::custom_bits::NO_AI != 0)
    }

    /// True when the player is freely controlling Rayman on foot and may enter
    /// first-person look mode (via middle-click or scroll zoom-in). Disallowed
    /// during cutscenes, Shock Rocket flight, vehicles/minigames (`Mic_mSnowSurf`,
    /// `Mic_mRailsurf`, `Mic_mRayKart`, cannons, boats), or whenever Rayman is
    /// hidden or input-locked (`NO_AI` / `NO_MECHANICS` / external `UByte_4 > 0`).
    pub fn can_first_person_look(&self) -> bool {
        if self.is_camera_scripted() || self.shock_rocket_actor().is_some() {
            return false;
        }
        let Some(a) = self.main_actor else { return false };
        let actor = &self.actors[a];
        if !actor.visible() {
            return false;
        }
        let blocked_bits = crate::world::custom_bits::NO_AI | crate::world::custom_bits::NO_MECHANICS;
        if actor.custom_bits & blocked_bits != 0 {
            return false;
        }
        if self.is_externally_input_locked(actor) {
            return false;
        }
        true
    }

    /// True when the current scripted camera is a cutscene (not active gameplay
    /// like Shock Rocket steering or a playable bossfight) and may offer the
    /// skip prompt.
    pub fn is_cutscene_skippable(&self) -> bool {
        if !self.is_camera_scripted() || self.shock_rocket_actor().is_some() {
            return false;
        }
        if self.cinemascope || self.cine.active_camera.is_some() {
            return true;
        }
        let mut rayman_playable = false;
        if let Some(a) = self.main_actor {
            let actor = &self.actors[a];
            let is_rayman = actor.name.eq_ignore_ascii_case("Rayman")
                || actor.family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("Rayman"));
            let is_playable_vehicle = actor.model.as_deref().is_some_and(|m| {
                m.eq_ignore_ascii_case("Mic_mRailsurf")
                    || m.eq_ignore_ascii_case("Mic_mSnowSurf")
                    || m.eq_ignore_ascii_case("Mic_mRayKart")
                    || m.eq_ignore_ascii_case("Mic_mFabShuttle")
                    || m.eq_ignore_ascii_case("Mic_mGlobWaterfall")
                    || m.eq_ignore_ascii_case("Mic_mRazorFly")
                    || m.eq_ignore_ascii_case("SET_mRaymanToad")
                    || m.eq_ignore_ascii_case("ZHT_Sentinel")
                    || m.eq_ignore_ascii_case("NIN_m_SpaceFight")
                    || m.eq_ignore_ascii_case("LAU_mMastercagSnipe")
            });
            if is_playable_vehicle {
                return false;
            }
            if !is_rayman {
                return true;
            }
            if let Some(tgt) = self.camera.layers[1].target_actor {
                if tgt != a && self.actors.get(tgt).is_some_and(|t| t.active) && !self.is_non_rocket_fist(tgt) {
                    return true;
                }
            }
            let locked = self.is_externally_input_locked(actor);
            if locked && self.camera.is_forced() {
                return true;
            }
            rayman_playable = !locked;
        }
        // `StdCamer` with `NO_AI` is a cutscene unless Rayman is freely
        // playable in a bossfight (e.g. `lept_15` SpaceFight / `moor_19` arena).
        if self.find("StdCamer").is_some_and(|a| self.actors[a].custom_bits & crate::world::custom_bits::NO_AI != 0) {
            return !(rayman_playable && self.has_active_boss());
        }
        false
    }

    /// The camera position, target and focal multiplier computed by the game's
    /// scripts (`StdCamer`), if `Cam_UpdatePosition` has run or a cutscene
    /// script took direct control of `StdCamer` (`custom_bits::NO_AI`).
    pub fn camera_view(&self) -> Option<(Vec3, Vec3, f32)> {
        if let Some((_, pos, fwd)) = self.cine.active_camera {
            return Some((pos, pos + fwd * 5.0, self.camera.layers[1].focal));
        }
        if let Some(a) = self.find("StdCamer") {
            let cam = &self.actors[a];
            if cam.custom_bits & crate::world::custom_bits::NO_AI != 0 {
                let pos = cam.position();
                let forward = cam.sighting().normalize_or(Vec3::X);
                return Some((pos, pos + forward * 5.0, self.camera.layers[1].focal));
            }
        }
        self.camera.updated.then_some((self.camera.position, self.camera.target, self.camera.layers[1].focal))
    }

    /// Screen-up (`banking` / local `+Z`) axis of the active scripted camera.
    /// Honoring `StdCamer`'s explicit banking keeps steep downward scripted
    /// cameras (like `wood_11`'s `Mic_mGlobWaterfall` ascent) right-side-up so
    /// screen left/right matches `PadHorizontalAxis` instead of rolling 180°.
    pub fn camera_up(&self) -> Vec3 {
        if self.cine.active_camera.is_some() {
            return Vec3::Z;
        }
        if let Some(a) = self.find("StdCamer") {
            let cam = &self.actors[a];
            if cam.custom_bits & crate::world::custom_bits::NO_AI != 0 {
                let up = cam.rotation().z_axis;
                if up.length_squared() > 0.25 {
                    return up.normalize();
                }
            }
        }
        Vec3::Z
    }

    /// Target point computed from the camera's target actor and `shift_target`.
    fn compute_cam_target(&self) -> Vec3 {
        let p = &self.camera.layers[1];
        let who = p
            .target_actor
            .filter(|&t| self.actors.get(t).is_some_and(|a| a.active) && !self.is_non_rocket_fist(t))
            .or(self.main_actor);
        match who {
            Some(a) => {
                let actor = &self.actors[a];
                actor.position() + actor.rotation() * p.shift_target
            }
            None => self.camera.target,
        }
    }

    /// Ideal camera position behind the target actor using `dist_min`/`dist_max`
    /// and `angle_theta`.
    fn compute_best_pos(&self) -> Vec3 {
        let p = &self.camera.layers[1];
        let target = self.compute_cam_target();
        let dist = ((p.dist_min + p.dist_max) * 0.5).clamp(p.bound_dist_min.max(0.5), p.bound_dist_max.max(1.0));
        let behind = if let Some((axis, _)) = p.ref_axis {
            Vec3::new(axis.x, axis.y, 0.0).normalize_or(Vec3::Y)
        } else if let Some(a) = p
            .target_actor
            .filter(|&t| self.actors.get(t).is_some_and(|a| a.active) && !self.is_non_rocket_fist(t))
            .or(self.main_actor)
        {
            let f = self.actors[a].sighting();
            -Vec3::new(f.x, f.y, 0.0).normalize_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        let theta = p.angle_theta.clamp(-1.2, 1.2);
        target + behind * (dist * theta.cos()) + Vec3::Z * (dist * theta.sin().abs().max(0.15)) + p.shift_pos
    }

    fn update_camera_position(&mut self, me: ActorId) {
        self.camera.ensure_layer1();
        if self.camera.mode == 1 {
            if let Some((eye, forward)) = self.camera.fp_view {
                let forward = forward.normalize_or(Vec3::X);
                self.camera.position = eye;
                self.camera.target = eye + forward * 5.0;
                self.camera.forced_position_active = false;
                self.camera.forced_target_active = false;
                self.camera.forced_ref_axis_active = false;
                self.camera.layer1_dirty = false;
                self.camera.updated = true;
                let m = look_transform(eye, eye + forward);
                self.actors[me].transform = m;
                self.actors[me].prev_transform = m;
                return;
            }
        }
        let dt = (self.clock.delta_ms as f32 * 0.001).clamp(1.0 / 240.0, 0.1);
        let p = self.camera.layers[1].clone();
        let desired_target = p.forced_target.unwrap_or_else(|| self.compute_cam_target());
        let mut desired_pos = p.forced_position.unwrap_or_else(|| self.compute_best_pos());

        // Keep out of solid front-facing walls unless `NoObstacle` or
        // `NoVisibility` is set, or the script explicitly forced the camera
        // position/target (`Rayman3.exe` `0x4e5793` / `0x4e58c1` / `0x4e5bee`:
        // visibility raycasting is skipped under `NO_VISIBILITY`, and obstacle
        // pull-in is skipped whenever `FORCE_POSITION` or `FORCE_TARGET` is
        // active — preventing forced boss cameras like `moor_19` Céloche's
        // `SET_ODA_GenCamera_CamFight2` from slamming onto arena geometry).
        let skip_collision_ray = (p.flags & (cam_flags::NO_OBSTACLE | cam_flags::NO_VISIBILITY)) != 0
            || p.forced_position.is_some()
            || p.forced_target.is_some();
        let lift_above_ground = |collision: &crate::collide::CollisionWorld, pos: &mut Vec3| {
            if let Some(hit) = collision.ray_static_where(
                *pos + Vec3::Z * 1.6,
                *pos - Vec3::Z * 0.6,
                true,
                |f| f & (r3_data::level::collision::flags::NO_COLLISION | r3_data::level::collision::flags::WATER) == 0,
            ) {
                if hit.normal.z > 0.55
                    && hit.point.z > pos.z - 0.45
                    && hit.point.z <= desired_target.z + 2.5
                {
                    pos.z = pos.z.max(hit.point.z + 0.55);
                }
            }
        };
        let keep_above_ground = !self.cinemascope && self.cine.active_camera.is_none();
        if !skip_collision_ray {
            if let Some(hit) = self.collision.ray(desired_target, desired_pos, true) {
                let dir = (desired_pos - desired_target).normalize_or_zero();
                desired_pos = desired_target + dir * (hit.distance - 0.35).max(0.4);
            }
        } else if keep_above_ground {
            // Even when `NO_VISIBILITY` / `Cam_ForcePosition` skips the target->cam
            // wall ray, keep non-cutscene gameplay cameras clear of solid ground
            // directly overhead (e.g. sloped hill waypoints like `Wood_50`'s exit
            // corridor forcing `z = 1.83` underneath ground at `z = 1.98..2.20`).
            lift_above_ground(&self.collision, &mut desired_pos);
        }

        if !self.camera.updated {
            self.camera.position = desired_pos;
            self.camera.target = desired_target;
        } else {
            if p.flags & cam_flags::NO_TARGET_PARSING != 0 {
                self.camera.target = desired_target;
            } else {
                let step = (p.target_speed.max(1.0) * dt).min(1.0);
                self.camera.target = self.camera.target.lerp(desired_target, step);
            }
            if p.flags & cam_flags::NO_LINEAR_PARSING != 0 {
                self.camera.position = desired_pos;
            } else {
                let diff = desired_pos - self.camera.position;
                let max_move = p.linear_speed.max(1.0) * dt;
                if diff.length() <= max_move {
                    self.camera.position = desired_pos;
                } else {
                    self.camera.position += diff.normalize() * max_move;
                }
            }
        }
        if skip_collision_ray && keep_above_ground {
            lift_above_ground(&self.collision, &mut self.camera.position);
        }
        self.camera.forced_position_active = p.forced_position.is_some();
        self.camera.forced_target_active = p.forced_target.is_some();
        self.camera.forced_ref_axis_active = p.ref_axis.is_some();
        self.camera.layer1_dirty = false;
        self.camera.updated = true;

        if p.flags & cam_flags::FIXED_ORIENTATION != 0 {
            self.actors[me].set_position(self.camera.position);
        } else {
            let m = look_transform(self.camera.position, self.camera.target);
            self.actors[me].transform = m;
        }
    }

    pub(crate) fn camera_condition(&self, name: &str, args: &[Value]) -> Option<bool> {
        let layer = args.first().map_or(1, |v| v.int());
        Some(match name {
            "Cam_IsFlagForcedPosition" => self.camera.layer(layer).forced_position.is_some(),
            _ => return None,
        })
    }

    pub(crate) fn camera_function(&self, name: &str, args: &[Value]) -> Option<Value> {
        let layer = args.first().map_or(1, |v| v.int());
        Some(match name {
            "Cam_GetShiftTarget" => Value::Vector(self.camera.layer(layer).shift_target),
            "Cam_GetShiftPos" => Value::Vector(self.camera.layer(layer).shift_pos),
            "Cam_GetDistMin" => Value::Float(self.camera.layer(layer).dist_min),
            "Cam_GetDistMax" => Value::Float(self.camera.layer(layer).dist_max),
            "Cam_GetAngleTheta" => Value::Float(self.camera.layer(layer).angle_theta),
            "Cam_GetFocal" => Value::Float(self.camera.layer(layer).focal),
            "Cam_ComputeTargetWithTgtPerso" => Value::Vector(self.compute_cam_target()),
            "Cam_GetCurrentTargetPosition" => Value::Vector(self.camera.target),
            "Cam_GetBestPos" => Value::Vector(self.compute_best_pos()),
            _ => return None,
        })
    }

    pub(crate) fn camera_procedure(&mut self, name: &str, args: &[Value], me: ActorId) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let layer = arg(0).int();
        let enable = arg(1).int();
        let set_flag = |this: &mut World, bit: u32| {
            this.camera.modify_layer(layer, |p| {
                if enable > 0 {
                    p.flags |= bit;
                } else {
                    p.flags &= !bit;
                }
            });
        };
        match name {
            "Cam_UpdatePosition" => self.update_camera_position(me),
            "Cam_ChangeShiftTarget" => {
                let v = arg(2).vector();
                let default = CameraParams::default().shift_target;
                self.camera.modify_layer(layer, |p| {
                    if enable > 0 {
                        p.shift_target = v;
                    } else if enable == 0 {
                        if v.length_squared() > 1e-6 {
                            p.shift_target += v;
                        } else {
                            p.shift_target = Vec3::ZERO;
                        }
                    } else {
                        p.shift_target = default;
                    }
                });
            }
            "Cam_ChangeShiftPos" => {
                let v = arg(2).vector();
                let default = CameraParams::default().shift_pos;
                self.camera.modify_layer(layer, |p| {
                    if enable > 0 {
                        p.shift_pos = v;
                    } else if enable == 0 {
                        p.shift_pos = Vec3::ZERO;
                    } else {
                        p.shift_pos = default;
                    }
                });
            }
            "Cam_ChangeDistMin" => {
                let v = arg(2).float();
                let base = if layer == 1 { self.camera.layers[0].dist_min } else { CameraParams::default().dist_min };
                self.camera.modify_layer(layer, |p| {
                    if enable > 0 {
                        p.dist_min = v;
                    } else if enable < 0 {
                        p.dist_min = base;
                    }
                });
            }
            "Cam_ChangeDistMax" => {
                let v = arg(2).float();
                let base = if layer == 1 { self.camera.layers[0].dist_max } else { CameraParams::default().dist_max };
                self.camera.modify_layer(layer, |p| {
                    if enable > 0 {
                        p.dist_max = v;
                    } else if enable < 0 {
                        p.dist_max = base;
                    }
                });
            }
            "Cam_ChangeBoundDistMin" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.bound_dist_min = v);
                }
            }
            "Cam_ChangeBoundDistMax" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.bound_dist_max = v);
                }
            }
            "Cam_ChangeAngleAlpha" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.angle_alpha = v);
                }
            }
            "Cam_ChangeAngleTheta" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.angle_theta = v);
                }
            }
            "Cam_ChangeLinearSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.linear_speed = v);
                }
            }
            "Cam_ChangeLinearIncreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.linear_inc = v);
                }
            }
            "Cam_ChangeLinearDecreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.linear_dec = v);
                }
            }
            "Cam_ChangeAngularSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.angular_speed = v);
                }
            }
            "Cam_ChangeAngularIncreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.angular_inc = v);
                }
            }
            "Cam_ChangeAngularDecreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.angular_dec = v);
                }
            }
            "Cam_ChangeTargetSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.target_speed = v);
                }
            }
            "Cam_ChangeTargetIncreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.target_inc = v);
                }
            }
            "Cam_ChangeTargetDecreaseSpeed" => {
                let v = arg(2).float();
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.target_dec = v);
                }
            }
            "Cam_ChangeFocal" => {
                let v = arg(2).float().max(0.1);
                if enable > 0 {
                    self.camera.modify_layer(layer, |p| p.focal = v);
                }
            }
            "Cam_ChangeTgtPerso" => {
                let who = if enable > 0 { self.arg_actor(args, 2) } else { None };
                self.camera.modify_layer(layer, |p| p.target_actor = who);
            }
            "Cam_SetFlagNoDynamicTarget" => set_flag(self, cam_flags::NO_DYNAMIC_TARGET),
            "Cam_SetFlagNoAverageMoveTgtPerso" => set_flag(self, cam_flags::NO_AVERAGE_MOVE_TGT),
            "Cam_SetFlagNoParseCutAngle" => set_flag(self, cam_flags::NO_PARSE_CUT_ANGLE),
            "Cam_SetFlagNoVisibility" => set_flag(self, cam_flags::NO_VISIBILITY),
            "Cam_SetFlagNoDynChangeTheta" => set_flag(self, cam_flags::NO_DYN_CHANGE_THETA),
            "Cam_SetFlagNoDynSpeed" => set_flag(self, cam_flags::NO_DYN_SPEED),
            "Cam_SetFlagNoLinearParsing" => set_flag(self, cam_flags::NO_LINEAR_PARSING),
            "Cam_SetFlagNoLinearInertia" => set_flag(self, cam_flags::NO_LINEAR_INERTIA),
            "Cam_SetFlagNoAngularParsing" => set_flag(self, cam_flags::NO_ANGULAR_PARSING),
            "Cam_SetFlagNoAngularInertia" => set_flag(self, cam_flags::NO_ANGULAR_INERTIA),
            "Cam_SetFlagNoTargetParsing" => set_flag(self, cam_flags::NO_TARGET_PARSING),
            "Cam_SetFlagNoTargetInertia" => set_flag(self, cam_flags::NO_TARGET_INERTIA),
            "Cam_SetFlagFixedOrientation" => set_flag(self, cam_flags::FIXED_ORIENTATION),
            "Cam_SetFlagNoObstacle" => set_flag(self, cam_flags::NO_OBSTACLE),
            "Cam_ChangeConstants" => {
                self.camera.constants_id = arg(0).int();
            }
            "Cam_SaveConstants" => {
                self.camera.saved_constants_id = self.camera.constants_id;
            }
            "Cam_RestoreConstants" => {
                self.camera.constants_id = self.camera.saved_constants_id;
            }
            "Cam_ForceTarget" => {
                let v = (enable > 0).then(|| arg(2).vector());
                self.camera.modify_layer(layer, |p| p.forced_target = v);
            }
            "Cam_ForcePosition" => {
                let v = (enable > 0).then(|| arg(2).vector());
                self.camera.modify_layer(layer, |p| p.forced_position = v);
            }
            "Cam_ForceRefAxis" => {
                let v = (enable > 0).then(|| (arg(2).vector(), arg(3).vector()));
                self.camera.modify_layer(layer, |p| p.ref_axis = v);
            }
            "Cam_ForceBestPos" => {
                let best = self.compute_best_pos();
                self.camera.position = best;
                self.actors[me].set_position(best);
            }
            "Cam_ForceNormalState" => {
                let base = self.camera.layers[0].clone();
                self.camera.layers[1] = base;
                self.camera.layer1_dirty = false;
            }
            "Cam_SetCameraModeForEngine" => {
                // While the viewer's first-person look mode is active (`fp_view.is_some()`),
                // keep `mode = 1` so `StdCam.rule[1]`/`rule[2]` cannot clobber look mode
                // and break `NIK_mChameleon` Matuvu targeting on the same tick.
                if self.camera.fp_view.is_none() {
                    self.camera.mode = arg(0).int();
                }
            }
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swamp_60_entrance_mushrooms_do_not_trigger_boss_camera() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "Swamp_60").unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut world = World::new(&level, ai, &chars);
        // Fast-forward past the Swamp_60 intro cutscene (starts on tick 1-2) so Rayman stands on the entrance mushrooms.
        for tick in 0..2400 {
            world.set_sound_playback_status(false, false);
            world.step(1.0 / 60.0);
            if tick > 30 && !world.cinemascope && world.cine.active_camera.is_none() {
                break;
            }
        }
        assert!(!world.cinemascope && world.cine.active_camera.is_none(), "Swamp_60 intro cutscene should finish");
        for _ in 0..30 {
            world.step(1.0 / 60.0);
        }
        assert!(
            !world.is_boss_camera_active(),
            "Swamp_60 entrance mushrooms (400u from Bégoniax) must not hijack into boss camera"
        );
        let main = world.main_actor.map(|a| (world.actors[a].name.clone(), world.actors[a].mind.as_ref().and_then(|m| m.vars.get(4)).map(|v| v.int())));
        let tgt = world.camera.layers[1].target_actor.map(|a| world.actors[a].name.clone());
        let std_no_ai = world.find("StdCamer").is_some_and(|a| world.actors[a].custom_bits & crate::world::custom_bits::NO_AI != 0);
        assert!(
            !world.is_camera_scripted(),
            "Swamp_60 entrance mushrooms must keep free orbit camera (cinemascope={}, cine_cam={:?}, rocket={:?}, boss={}, main={:?}, tgt={:?}, forced={}, std_no_ai={})",
            world.cinemascope,
            world.cine.active_camera.is_some(),
            world.shock_rocket_actor(),
            world.is_boss_camera_active(),
            main,
            tgt,
            world.camera.is_forced(),
            std_no_ai,
        );
        // Even if `ODA_Director` points at `FRG_CamBegoEntry` on the mushrooms,
        // it must not trigger the boss camera hijack while Bégoniax is 400u away.
        if let (Some(oda), Some(bego_entry)) = (world.find("ODA_Director"), world.find("FRG_CamBegoEntry")) {
            let ptr = world.actors[bego_entry].data;
            if let Some(mind) = world.actors[oda].mind.as_mut() {
                if let Some(v) = mind.vars.get_mut(123) {
                    *v = Value::Int(1);
                }
                if let Some(v) = mind.vars.get_mut(13) {
                    *v = Value::Ptr(Some(ptr));
                }
            }
            world.camera.forced_position_active = true;
            world.camera.layers[1].forced_position = Some(world.actors[world.main_actor.unwrap()].position() + Vec3::new(0.0, -5.0, 4.0));
            assert!(
                !world.is_boss_camera_active(),
                "FRG_CamBegoEntry must not trigger boss camera while Bégoniax is asleep/far away"
            );
        }
    }

    #[test]
    fn flash_10_curved_punch_cart_does_not_hijack_camera() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "flash_10").unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut world = World::new(&level, ai, &chars);
        for tick in 0..2400 {
            world.set_sound_playback_status(false, false);
            world.step(1.0 / 60.0);
            if tick > 30 && !world.cinemascope && world.cine.active_camera.is_none() {
                break;
            }
        }
        let main = world.main_actor.unwrap();
        for pos in [Vec3::new(281.7, -261.6, -99.8), Vec3::new(281.7, -260.5, -99.8)] {
            world.actors[main].set_position(pos);
            for _ in 0..15 {
                world.step(1.0 / 60.0);
            }
            assert!(
                !world.is_boss_camera_active(),
                "flash_10 cart at {pos:?} must not trigger boss camera hijack"
            );
            assert!(
                !world.is_camera_scripted(),
                "flash_10 cart at {pos:?} must keep free orbit camera"
            );
        }
    }

    #[test]
    fn moor_19_boss_camera_faces_celoche_and_never_flips_inside_boss() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "moor_19").unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut world = World::new(&level, ai, &chars);
        let ray = world.find("Rayman").unwrap();
        let celo = world.find("XAP_Celoche").unwrap();
        let plonge = world.find("XAP_GenDetecteRay_Plonge").unwrap();
        let p10 = world.actors[celo]
            .mind
            .as_ref()
            .and_then(|m| m.vars.get(10))
            .and_then(|v| v.ptr())
            .and_then(|p| world.actors.iter().position(|a| a.data == p));
        for _ in 0..240 {
            world.step(1.0 / 60.0);
        }
        world.actors[plonge].custom_bits |= 1u64 << 32;
        let arena_wp = world.waypoints.iter().find(|(p, _)| p.offset == 0x10c2a4).map(|(_, w)| w.position).unwrap();
        world.actors[ray].set_position(arena_wp);
        world.actors[ray].prev_transform = world.actors[ray].transform;
        for _ in 0..80 {
            world.step(1.0 / 60.0);
        }
        if let Some(p10i) = p10 {
            world.actors[p10i].custom_bits |= 1u64 << 32;
        }
        for _ in 0..900 {
            world.step(1.0 / 60.0);
        }

        // Céloche's body rises above its arena floor pivot (`z = -50`) around
        // `WayPoint_64` (`[211.5, 78.8, -25.0]`).
        let celo_center = Vec3::new(211.5, 78.8, -25.0);

        // Verify every player position reported in the bug log (plus the far
        // side of the arena): `SET_ODA_GenCamera_CamFight2` must NOT retain
        // stale pre-fight `forced_target`, must stay behind Rayman facing
        // inward toward Céloche, and must NEVER slam into Céloche's arena
        // column (`[194.4, 88.2]`) facing the outer wall.
        for pos in [
            Vec3::new(242.5, 118.8, -29.4),
            Vec3::new(227.6, 133.4, -29.5),
            Vec3::new(231.5, 107.8, -29.4),
            Vec3::new(219.7, 121.7, -29.5),
            Vec3::new(224.7, 101.3, -27.6),
            Vec3::new(150.0, 88.2, -29.4),
            Vec3::new(194.4, 45.0, -29.4),
        ] {
            world.actors[ray].set_position(pos);
            world.actors[ray].prev_transform = world.actors[ray].transform;
            // Let smooth camera parsing settle at this arena vantage point.
            for _ in 0..240 {
                world.step(1.0 / 60.0);
            }
            assert!(world.is_boss_camera_active(), "moor_19 CamFight2 must stay active at {pos:?}");
            assert!(world.is_camera_scripted() && !world.is_cutscene_skippable());
            assert!(
                world.camera.layers[1].forced_target.is_none(),
                "stale pre-fight forced_target must expire on layer 1 (got {:?} at {pos:?})",
                world.camera.layers[1].forced_target,
            );
            let (cam_pos, cam_tgt, _) = world.camera_view().expect("camera_view");
            let ray_pos = world.actors[ray].position();
            let radial_ray = (ray_pos - celo_center).truncate();
            let radial_cam = (cam_pos - celo_center).truncate();
            assert!(
                radial_cam.length() > radial_ray.length() + 10.0,
                "camera must stay radially behind Rayman at {pos:?} (cam={cam_pos:.1}, ray={ray_pos:.1})",
            );
            let look = (cam_tgt - cam_pos).normalize_or_zero();
            let to_ray = (ray_pos + Vec3::Z * 3.0 - cam_pos).normalize_or_zero();
            let to_celo = (celo_center - cam_pos).normalize_or_zero();
            assert!(
                look.dot(to_ray) > 0.90,
                "camera must frame Rayman at {pos:?} (dot={:.2}, cam={cam_pos:.1} -> {cam_tgt:.1})",
                look.dot(to_ray),
            );
            assert!(
                look.dot(to_celo) > 0.85,
                "camera must look inward toward Céloche at {pos:?} (dot={:.2}, cam={cam_pos:.1} -> {cam_tgt:.1})",
                look.dot(to_celo),
            );
        }

        // Sweep smoothly around the northeast quadrant where the 50-75u
        // camera flips happened in `latest.log` and confirm zero jumps.
        let mut prev_cam = world.camera_view().unwrap().0;
        let mut max_jump = 0.0f32;
        for i in 0..=180 {
            let angle = (i as f32 / 180.0) * std::f32::consts::PI * 0.75;
            let p = Vec3::new(211.5 + 38.0 * angle.cos(), 78.8 + 38.0 * angle.sin(), -29.4);
            world.actors[ray].set_position(p);
            world.actors[ray].prev_transform = world.actors[ray].transform;
            if i == 0 {
                for _ in 0..240 {
                    world.step(1.0 / 60.0);
                }
                prev_cam = world.camera_view().unwrap().0;
                continue;
            }
            world.step(1.0 / 60.0);
            let cur_cam = world.camera_view().unwrap().0;
            max_jump = max_jump.max(cur_cam.distance(prev_cam));
            prev_cam = cur_cam;
        }
        assert!(max_jump < 3.0, "orbiting Céloche must never teleport the camera (max_jump={max_jump:.2}u)");
    }

    #[test]
    fn wood_50_exit_hill_keeps_orbit_camera_and_stays_above_ground() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "wood_50").unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut world = World::new(&level, ai, &chars);
        for tick in 0..2400 {
            world.set_sound_playback_status(false, false);
            world.step(1.0 / 60.0);
            if tick > 30 && !world.cinemascope && world.cine.active_camera.is_none() {
                break;
            }
        }
        let ray = world.find("Rayman").unwrap();
        for pos in [
            Vec3::new(-80.1, 24.0, 2.72),
            Vec3::new(-81.4, 24.1, 2.72),
            Vec3::new(-76.9, 23.8, 2.72),
        ] {
            world.actors[ray].set_position(pos);
            world.actors[ray].prev_transform = world.actors[ray].transform;
            world.sync_camera(Vec3::new(-73.5, 23.5, 4.5), (pos - Vec3::new(-73.5, 23.5, 4.5)).normalize());
            for _ in 0..60 {
                world.step(1.0 / 60.0);
                // Even if `ODA_Director.Boolean_123` flickers off while `StdCamer`
                // stays in `rule[1]` (`UByte_64 == 17`), the non-boss exit corridor
                // must never hijack the free orbit camera.
                assert!(
                    !world.is_boss_camera_active(),
                    "Wood_50 exit hill at {pos:?} must not trigger boss camera"
                );
                assert!(
                    !world.is_camera_scripted(),
                    "Wood_50 exit hill at {pos:?} must keep free orbit camera"
                );
                // And `StdCamer` itself must stay strictly above the hillside ground.
                if let Some((cam_pos, _, _)) = world.camera_view() {
                    if let Some(hit) = world.collision.ray_where(
                        cam_pos + Vec3::Z * 1.6,
                        cam_pos - Vec3::Z * 0.6,
                        true,
                        |f| f & (r3_data::level::collision::flags::NO_COLLISION | r3_data::level::collision::flags::WATER) == 0,
                    ) {
                        if hit.normal.z > 0.55 {
                            assert!(
                                cam_pos.z >= hit.point.z + 0.45,
                                "StdCamer sank underground at {cam_pos:.2} (ground={:.2})",
                                hit.point.z,
                            );
                        }
                    }
                }
            }
            // Simulate `ODA_Director.Boolean_123` turning off for a frame while
            // `StdCamer` still holds `UByte_64 == 17` and `forced_position`.
            if let Some(oda) = world.find("ODA_Director") {
                if let Some(mind) = world.actors[oda].mind.as_mut() {
                    if let Some(v) = mind.vars.get_mut(123) {
                        *v = Value::Bool(false);
                    }
                }
            }
            assert!(
                !world.is_boss_camera_active() && !world.is_camera_scripted(),
                "transient Boolean_123=false on Wood_50 exit hill must not hijack orbit camera"
            );
        }
    }

    #[test]
    fn tower_30_turret_reticle_tracks_aim_and_locks_shuttles() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(r3_data::install::guess)
            .and_then(|d| r3_data::install::data_dir(&d))
        else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "Tower_30").unwrap();
        let chars = r3_data::level::character::Characters::read(&level).unwrap();
        let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
        let mut world = World::new(&level, ai, &chars);

        // Advance past intro cutscene into flight (`rule[1]`).
        for _ in 0..2400 {
            world.set_sound_playback_status(false, false);
            world.step(1.0 / 60.0);
            if world.razorfly_mode() == Some(RazorFlyMode::Flight) {
                break;
            }
        }
        assert_eq!(world.razorfly_mode(), Some(RazorFlyMode::Flight));
        assert!(world.turret_reticle().is_none(), "reticle must stay hidden during free flight");

        // Switch `Mic_RazorFly` directly into its rear turret state (`RazorFly.state4`,
        // `lvl:0x622034`) & behavior (`rule[2]`) just like `macro@lvl:0x64ac88` does.
        let rf_id = world.main_actor.expect("Mic_RazorFly main actor");
        let state4_ptr = r3_data::level::memory::Ptr { file: r3_data::level::memory::FileId::Lvl, offset: 0x622034 };
        world.change_action(rf_id, Some(state4_ptr));
        let rule2_ptr = world.actors[rf_id]
            .mind
            .as_ref()
            .and_then(|m| world.ai.model(m.model))
            .and_then(|mdl| mdl.rules.get(2))
            .map(|b| b.at)
            .expect("Mic_mRazorFly.rule[2]");
        if let Some(mind) = world.actors[rf_id].mind.as_mut() {
            let wp = mind.vars[47].clone();
            mind.vars[23] = wp;
            mind.vars[27] = Value::Float(0.0);
            mind.vars[28] = Value::Float(0.0);
            mind.rule = Some(rule2_ptr);
        }
        for _ in 0..8 {
            world.step(1.0 / 60.0);
        }
        assert_eq!(world.razorfly_mode(), Some(RazorFlyMode::Turret));

        let project = |world: &World, pt: Vec3| -> (f32, f32) {
            let (cam_pos, cam_tgt, _) = world.camera_view().expect("StdCamer view in turret mode");
            let up = world.camera_up();
            let fwd = (cam_tgt - cam_pos).normalize();
            let right = fwd.cross(up).normalize();
            let true_up = right.cross(fwd).normalize();
            let d = pt - cam_pos;
            let z = d.dot(fwd).max(0.1);
            (d.dot(right) / z, d.dot(true_up) / z)
        };

        let center_ret = world.turret_reticle().expect("reticle active in turret mode");
        let (cx, cy) = project(&world, center_ret.aim_point);
        assert!(cx.abs() < 0.25 && cy.abs() < 0.65, "centered turret should project on screen (got {cx:.3}, {cy:.3})");

        // Steer RIGHT (`dx > 0`): reticle must move toward screen-right (+X).
        world.steer_razorfly(160.0, 0.0, 1.0 / 60.0);
        world.step(1.0 / 60.0);
        let right_ret = world.turret_reticle().expect("reticle right");
        let (rx, _) = project(&world, right_ret.aim_point);
        assert!(rx > cx + 0.08, "steering right must move reticle right (cx={cx:.3} -> rx={rx:.3})");

        // Steer UP (`dy < 0`): reticle must move toward screen-up (+Y).
        world.steer_razorfly(-160.0, -160.0, 1.0 / 60.0);
        world.step(1.0 / 60.0);
        let up_ret = world.turret_reticle().expect("reticle up");
        let (_, uy) = project(&world, up_ret.aim_point);
        assert!(uy > cy + 0.08, "steering up must move reticle up (cy={cy:.3} -> uy={uy:.3})");

        // Place an active visible enemy shuttle (extended custom bit 16384) directly on the
        // firing ray and verify target lock activates and snaps distance to the shuttle.
        let aim_dir = (up_ret.aim_point - up_ret.muzzle_point).normalize();
        let shuttle_pos = up_ret.muzzle_point + aim_dir * 4.5;
        let shuttle_idx = world
            .actors
            .iter()
            .position(|a| a.name.eq_ignore_ascii_case("ALW_ShuttleTower30") || a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("Mic_mShuttleTower30")))
            .expect("shuttle actor slot");
        world.actors[shuttle_idx].active = true;
        world.actors[shuttle_idx].spo_flags = 0;
        world.actors[shuttle_idx].custom_bits |= 16384u64 << 32;
        world.actors[shuttle_idx].set_position(shuttle_pos);

        let locked_ret = world.turret_reticle().expect("reticle locked");
        assert!(locked_ret.target_locked, "reticle must lock onto shuttle in firing line");
        let (lx, ly) = project(&world, locked_ret.aim_point);
        let (ux, uy_prev) = project(&world, up_ret.aim_point);
        assert!(
            (lx - ux).hypot(ly - uy_prev) < 0.005,
            "locking onto a shuttle must highlight without jumping the reticle via parallax"
        );

        // Remove the test shuttle and re-center aim: verify the reticle stays rock-steady
        // with ZERO mouse motion while idle, while holding fire (previously corrupted by
        // `script[3]`'s `RandomReal(-7, 7)`), and when a shuttle hits (`Float_34 = 2.0`).
        world.actors[shuttle_idx].active = false;
        if let Some(mind) = world.actors[rf_id].mind.as_mut() {
            mind.vars[27] = Value::Float(0.0);
            mind.vars[28] = Value::Float(0.0);
            mind.vars[34] = Value::Float(0.0);
        }
        world.input = Default::default();
        for _ in 0..4 {
            world.step(1.0 / 60.0);
        }
        let mut prev = project(&world, world.turret_reticle().unwrap().aim_point);
        let mut max_idle_delta = 0.0f32;
        for _ in 0..40 {
            world.step(1.0 / 60.0);
            let cur = project(&world, world.turret_reticle().unwrap().aim_point);
            max_idle_delta = max_idle_delta.max((cur.0 - prev.0).hypot(cur.1 - prev.1));
            prev = cur;
        }
        assert!(max_idle_delta < 0.02, "idle turret reticle must not jump (max_delta={max_idle_delta:.4})");

        // Hold fire for 45 ticks with zero mouse motion: aim angles must not drift randomly.
        let mut max_fire_delta = 0.0f32;
        for _ in 0..45 {
            world.input.pad_buttons.insert(15);
            world.step(1.0 / 60.0);
            let cur = project(&world, world.turret_reticle().unwrap().aim_point);
            max_fire_delta = max_fire_delta.max((cur.0 - prev.0).hypot(cur.1 - prev.1));
            prev = cur;
        }
        let f27 = world.actors[rf_id].mind.as_ref().unwrap().vars[27].float();
        let f28 = world.actors[rf_id].mind.as_ref().unwrap().vars[28].float();
        assert!(f27.abs() < 1e-4 && f28.abs() < 1e-4, "firing must not corrupt turret aim angles ({f27}, {f28})");
        assert!(max_fire_delta < 0.025, "firing turret reticle must stay steady (max_delta={max_fire_delta:.4})");

        // Shuttle hit impulse (`Float_34 = 2.0`): must not strobe ±18% vertically at 60Hz.
        world.input.pad_buttons.clear();
        world.actors[rf_id].mind.as_mut().unwrap().vars[34] = Value::Float(2.0);
        let mut max_hit_delta = 0.0f32;
        let mut max_hit_info = String::new();
        for t in 0..30 {
            world.step(1.0 / 60.0);
            let r = world.turret_reticle().unwrap();
            let cur = project(&world, r.aim_point);
            let d = (cur.0 - prev.0).hypot(cur.1 - prev.1);
            if d > max_hit_delta {
                max_hit_delta = d;
                max_hit_info = format!("t={t} locked={} dist={:.2} prev={prev:.3?} cur={cur:.3?}", r.target_locked, r.aim_point.distance(r.muzzle_point));
            }
            prev = cur;
        }
        assert!(max_hit_delta < 0.035, "shuttle hit must not strobe reticle vertically (max_delta={max_hit_delta:.4}, {max_hit_info})");
    }
}
