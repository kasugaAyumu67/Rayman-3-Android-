//! Playing Rayman in the viewer: the keys and mouse become the game's keys
//! and stick, and a modern orbit camera follows him.
//!
//! The player's keys are laid out the modern way (WASD, space jumps, the
//! mouse shoots and strafes) and press the keys the game binds its actions
//! to (`Key_Sauter`, `Key_Tirer`...), as its own options menu would rebind
//! them. The game's bindings then make its actions from those: jumping is
//! also the helicopter, shooting also moves text on.
//!
//! The camera turns with raw mouse motion (the cursor is captured while
//! playing), keeps walls out of the way by moving in front of them, and
//! drifts back behind Rayman when the mouse has been still for a moment and
//! he is moving.

use std::collections::HashSet;

use glam::Vec3;
use r3_sim::collide::CollisionWorld;
use r3_sim::{Controls, Input};

use crate::render::FlyCamera;

/// Radians per count of raw mouse motion.
const MOUSE_SENSITIVITY: f32 = 0.0022;
/// Base orbit-camera angular rates (radians/sec) at full Right Stick deflection.
const STICK_YAW_RATE: f32 = 2.65;
const STICK_PITCH_RATE: f32 = 1.95;
/// How long the mouse rests before the camera drifts behind Rayman.
const RECENTER_AFTER: f32 = 1.2;
/// How quickly it drifts back (share of the way per second).
const RECENTER_RATE: f32 = 1.6;
/// What the camera looks at, above Rayman's feet.
const LOOK_HEIGHT: f32 = 1.6;
const DISTANCE: (f32, f32, f32) = (2.5, 5.5, 14.0);
/// Kept between the camera and a wall it would be behind.
const WALL_MARGIN: f32 = 0.35;

/// What the player holds this frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct Keys {
    /// Right and forward, -1 to 1.
    pub move_axis: [f32; 2],
    pub jump: bool,
    pub shoot: bool,
    pub strafe: bool,
    pub crouch: bool,
    /// Hold to walk/sneak quietly (`PAD2_GetTrueAnalogForce` in 5..70 → `rayman.state83`,
    /// `UByte_0 = 1`, allowing Rayman to sneak up on Tribelles for bonus points).
    pub walk: bool,
    /// Grimace (`Key_Affiche_Jauge` → `Action_Affiche_Jauge` → `rayman.state173`,
    /// converting nearby Black Lums into Red Lums to restore HP once unlocked).
    pub grimace: bool,
    /// Middle mouse button (mouse wheel click) for first-person look mode.
    pub look: bool,
    /// Enter / Backspace for minigame & in-engine menu confirmations (`EngineMenu_Enter` / `EngineMenu_CloseSubMenu`).
    pub confirm: bool,
    pub back: bool,
}

/// Analog stick magnitude while holding Walk / Sneak (`0.35` → force `35.0`,
/// right inside `YLT_RaymanModel`'s `10..40` true quiet tiptoe/sneak band
/// `state83` → `state53`, `UByte_0 = 1`, so Tribelles never startle).
const WALK_STICK_SCALE: f32 = 0.35;

/// The game's actions whose keys the player's buttons press: jump,
/// shoot, strafe, crouch, first-person look, grimace (`Action_Affiche_Jauge`),
/// and keyboard slow-walk (`Action_Clavier_Ralentir`).
const GAME_KEYS: [&str; 7] = [
    "Key_Sauter",
    "Key_Tirer",
    "Key_Strafe",
    "Key_Baisser",
    "Key_Camera_Look",
    "Key_Affiche_Jauge",
    "Key_Walk",
];

/// Holding middle mouse at least this long exits look mode on release; a quick
/// click toggles look mode on/off hands-free.
const LOOK_HOLD_THRESHOLD: f32 = 0.35;
/// Eye height above Rayman's feet in first-person look mode.
const FIRST_PERSON_HEIGHT: f32 = 1.85;
const FIRST_PERSON_ZOOM_RANGE: (f32, f32) = (1.0, 10.0);

pub struct Play {
    /// Radians around Z (0 looks along +X) and up from the horizon (negative looks down).
    yaw: f32,
    pitch: f32,
    distance: f32,
    idle: f32,
    target: Option<Vec3>,
    /// True while first-person look mode (middle mouse click) is active.
    first_person: bool,
    /// Telephoto zoom multiplier in first-person look mode (`1.0..=10.0`).
    fp_zoom: f32,
    /// Previous frame's `keys.look` state and hold duration for click-toggle + hold-release.
    look_was_down: bool,
    look_hold_secs: f32,
    /// Raw mouse motion accumulated since the last `play_frame` (consumed by
    /// direct Shock Rocket steering when active).
    pending_mouse: [f32; 2],
    /// Camera-cut movement direction latching: when the active camera yaw jumps
    /// abruptly across a cut (e.g. scripted/orbit transition or doorway angle
    /// switch) while the player is holding a movement direction, keep steering
    /// relative to the pre-cut yaw until they release or turn the stick.
    last_camera_yaw: f32,
    last_stick_len: f32,
    last_stick_angle: f32,
    latched_yaw: Option<f32>,
    latched_stick_angle: f32,
    /// The game's keys for [`GAME_KEYS`], as the level's bindings have them.
    game_keys: [Option<u16>; 7],
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

impl Play {
    /// Starts behind a character facing `facing`, with the game's keys
    /// from `controls`.
    pub fn new(facing: Vec3, controls: &Controls) -> Play {
        let game_keys = GAME_KEYS.map(|name| {
            let key = controls.key_for(name);
            if key.is_none() {
                log::warn!("the game binds no key to {name}");
            }
            key
        });
        let initial_yaw = facing.y.atan2(facing.x);
        Play {
            yaw: initial_yaw,
            pitch: -0.25,
            distance: DISTANCE.1,
            idle: 0.0,
            target: None,
            first_person: false,
            fp_zoom: 1.0,
            look_was_down: false,
            look_hold_secs: 0.0,
            pending_mouse: [0.0, 0.0],
            last_camera_yaw: initial_yaw,
            last_stick_len: 0.0,
            last_stick_angle: 0.0,
            latched_yaw: None,
            latched_stick_angle: 0.0,
            game_keys,
        }
    }

    /// Takes raw mouse motion accumulated since the last frame.
    pub fn take_mouse_delta(&mut self) -> [f32; 2] {
        std::mem::take(&mut self.pending_mouse)
    }

    pub fn is_first_person(&self) -> bool {
        self.first_person
    }

    pub fn fp_zoom(&self) -> f32 {
        if self.first_person { self.fp_zoom } else { 1.0 }
    }

    /// Cancels first-person look mode (e.g. when a cutscene takes over).
    pub fn exit_first_person(&mut self) {
        self.first_person = false;
        self.fp_zoom = 1.0;
    }

    /// Updates first-person look mode from the middle mouse button:
    /// a quick click toggles it on/off, while holding >= 0.35s exits on release.
    pub fn update_look_button(&mut self, down: bool, dt: f32, facing: Vec3, allow: bool) {
        if !allow {
            self.exit_first_person();
            self.look_was_down = down;
            self.look_hold_secs = 0.0;
            return;
        }
        if down && !self.look_was_down {
            if self.first_person {
                self.exit_first_person();
            } else {
                self.first_person = true;
                self.fp_zoom = 1.0;
                self.yaw = facing.y.atan2(facing.x);
                self.pitch = 0.0;
                self.idle = 0.0;
            }
            self.look_hold_secs = 0.0;
        } else if down {
            self.look_hold_secs += dt;
        } else if self.look_was_down && self.first_person && self.look_hold_secs >= LOOK_HOLD_THRESHOLD {
            self.exit_first_person();
        }
        self.look_was_down = down;
    }

    /// Keeps the orbit yaw aligned with a scripted camera so returning to orbit
    /// play (e.g. after Frog Rayman or a boss cutscene) doesn't snap back.
    pub fn sync_yaw(&mut self, yaw: f32) {
        if !self.first_person {
            self.yaw = yaw;
        }
    }

    /// Current orbit camera `(yaw, pitch, distance)` for full-state quicksaves.
    pub fn camera_orbit(&self) -> (f32, f32, f32) {
        (self.yaw, self.pitch, self.distance)
    }

    /// Restores orbit camera `(yaw, pitch, distance)` cleanly after a quickload.
    pub fn restore_camera_orbit(&mut self, yaw: f32, pitch: f32, distance: f32) {
        self.yaw = yaw;
        self.pitch = pitch.clamp(-1.2, 0.9);
        self.distance = distance.clamp(DISTANCE.0, DISTANCE.2);
        self.idle = 0.0;
        self.target = None;
        self.first_person = false;
        self.fp_zoom = 1.0;
        self.latched_yaw = None;
        self.last_camera_yaw = yaw;
        self.last_stick_len = 0.0;
        self.pending_mouse = [0.0, 0.0];
    }

    /// Raw mouse motion in counts, scaled by `MouseSettings` sensitivity & axis inversion.
    pub fn mouse(&mut self, dx: f32, dy: f32, mouse: crate::settings::MouseSettings) {
        let mult = mouse.sensitivity.clamp(0.2, 3.0);
        let sdx = dx * mult * if mouse.invert_x { -1.0 } else { 1.0 };
        let sdy = dy * mult * if mouse.invert_y { -1.0 } else { 1.0 };
        self.pending_mouse[0] += sdx;
        self.pending_mouse[1] += sdy;
        let sens = if self.first_person { MOUSE_SENSITIVITY / self.fp_zoom.sqrt() } else { MOUSE_SENSITIVITY };
        let pitch_lim = if self.first_person { (-1.2, 1.2) } else { (-1.2, 0.9) };
        self.yaw -= sdx * sens;
        self.pitch = (self.pitch - sdy * sens).clamp(pitch_lim.0, pitch_lim.1);
        if sdx != 0.0 || sdy != 0.0 {
            self.idle = 0.0;
        }
    }

    /// Controller stick camera look (`rx > 0` turns right, `ry > 0` pitches up unless `invert_y`).
    pub fn stick_look(&mut self, rx: f32, ry: f32, dt: f32, sensitivity: f32, invert_y: bool) {
        if rx == 0.0 && ry == 0.0 {
            return;
        }
        let scale = sensitivity.clamp(0.4, 2.2) * if self.first_person { 1.0 / self.fp_zoom.sqrt() } else { 1.0 };
        let y_sign = if invert_y { -1.0 } else { 1.0 };
        let pitch_lim = if self.first_person { (-1.2, 1.2) } else { (-1.2, 0.9) };
        self.yaw -= rx * STICK_YAW_RATE * scale * dt;
        self.pitch = (self.pitch + ry * y_sign * STICK_PITCH_RATE * scale * dt).clamp(pitch_lim.0, pitch_lim.1);
        self.idle = 0.0;
    }

    /// Snaps the orbit camera directly behind Rayman's current facing (e.g. R3 click).
    pub fn recenter_behind(&mut self, facing: Vec3) {
        if !self.first_person {
            self.yaw = facing.y.atan2(facing.x);
            self.pitch = -0.25;
            self.idle = 0.0;
        }
    }

    /// The mouse wheel moves the orbit camera in and out, or zooms in first-person look mode.
    /// Scrolling in past the closest third-person distance seamlessly enters first-person look
    /// mode (just like middle-clicking the mouse wheel), and scrolling out past 1× exits back.
    pub fn zoom(&mut self, wheel: f32, allow_first_person: bool) {
        if wheel == 0.0 {
            return;
        }
        if self.first_person {
            if wheel < 0.0 && self.fp_zoom <= FIRST_PERSON_ZOOM_RANGE.0 + 0.02 {
                self.exit_first_person();
                self.distance = (DISTANCE.0 * (1.0 - wheel * 0.002)).clamp(DISTANCE.0, DISTANCE.2);
                self.idle = 0.0;
            } else {
                self.fp_zoom = (self.fp_zoom * (1.0 + wheel * 0.004)).clamp(FIRST_PERSON_ZOOM_RANGE.0, FIRST_PERSON_ZOOM_RANGE.1);
            }
        } else {
            let next = self.distance * (1.0 - wheel * 0.002);
            if wheel > 0.0 && allow_first_person && (self.distance <= DISTANCE.0 + 0.01 || next < DISTANCE.0) {
                self.distance = DISTANCE.0;
                self.first_person = true;
                self.fp_zoom = FIRST_PERSON_ZOOM_RANGE.0;
                self.pitch = self.pitch.clamp(-1.2, 1.2);
                self.idle = 0.0;
            } else {
                self.distance = next.clamp(DISTANCE.0, DISTANCE.2);
            }
        }
    }

    /// Smooth trigger-driven zoom in first-person look mode (`rate > 0` zooms in, `< 0` zooms out).
    pub fn zoom_first_person(&mut self, delta: f32) {
        if self.first_person && delta != 0.0 {
            self.fp_zoom = (self.fp_zoom * (1.0 + delta)).clamp(FIRST_PERSON_ZOOM_RANGE.0, FIRST_PERSON_ZOOM_RANGE.1);
        }
    }

    /// The game's input for these keys, the stick turned by the active camera
    /// yaw (`camera_yaw` overrides the orbit yaw while a scripted camera like
    /// Bégoniax's cauldron camera is active). Abrupt camera-yaw cuts while the
    /// player is holding a movement direction temporarily latch the pre-cut
    /// reference yaw until the player releases or noticeably turns the stick,
    /// so Rayman never unexpectedly spins backwards across room or camera cuts.
    pub fn input(&mut self, keys: Keys, camera_yaw: Option<f32>) -> Input {
        if self.first_person {
            self.latched_yaw = None;
            self.last_stick_len = 0.0;
            let mut key_set = HashSet::new();
            if let Some(k) = self.game_keys[4] {
                key_set.insert(k);
            }
            return Input { keys: key_set, ..Default::default() };
        }
        let [x, y] = keys.move_axis;
        let length = (x * x + y * y).sqrt();
        let mut stick = if length > 1.0 { [x / length, y / length] } else { [x, y] };
        let active_yaw = camera_yaw.unwrap_or(self.yaw);
        if length < 0.12 {
            self.latched_yaw = None;
        } else {
            let stick_angle = stick[1].atan2(stick[0]);
            if let Some(latched) = self.latched_yaw {
                let steered = wrap_pi(stick_angle - self.latched_stick_angle).abs() > 0.55;
                let converged = wrap_pi(active_yaw - latched).abs() < 0.15;
                if steered || converged {
                    self.latched_yaw = None;
                }
            } else if self.last_stick_len >= 0.12 {
                let yaw_jump = wrap_pi(active_yaw - self.last_camera_yaw).abs();
                let stick_steady = wrap_pi(stick_angle - self.last_stick_angle).abs() < 0.55;
                if yaw_jump > 0.35 && stick_steady {
                    self.latched_yaw = Some(self.last_camera_yaw);
                    self.latched_stick_angle = stick_angle;
                }
            }
            self.last_stick_angle = stick_angle;
        }
        let yaw = self.latched_yaw.unwrap_or(active_yaw);
        self.last_camera_yaw = active_yaw;
        self.last_stick_len = length;
        if keys.walk {
            stick = [stick[0] * WALK_STICK_SCALE, stick[1] * WALK_STICK_SCALE];
        }
        let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
        let right = forward.cross(Vec3::Z);
        let held = [keys.jump, keys.shoot, keys.strafe, keys.crouch, false, keys.grimace, keys.walk];
        let mut key_set: HashSet<u16> = held.iter().zip(&self.game_keys).filter(|(on, _)| **on).filter_map(|(_, k)| *k).collect();
        // Mirror gameplay actions onto authentic CPA Pad 0 button indices (`fix.lvl`):
        // 14 = Cross/A (Jump / EngineMenu_Enter), 15 = Square/X (Shoot),
        // 13 = Circle/B (Grimace / Action_Menu_Annuler), 12 = Triangle/Y (Look / CloseSubMenu),
        // 16 = L1/LB (Crouch/Roll), 17 = R1/RB (Strafe/Lock-on).
        let mut pad_buttons = HashSet::new();
        if keys.jump {
            pad_buttons.insert(14);
        }
        if keys.shoot {
            pad_buttons.insert(15);
        }
        if keys.grimace {
            pad_buttons.insert(13);
        }
        if keys.crouch {
            pad_buttons.insert(16);
        }
        if keys.strafe {
            pad_buttons.insert(17);
        }
        if keys.confirm {
            key_set.insert(28);
        }
        if keys.back {
            key_set.insert(14);
        }
        Input { stick, world_stick: right * stick[0] + forward * stick[1], keys: key_set, pad_buttons, ..Default::default() }
    }

    /// Follows the character at `position` (feet) facing `facing`; returns
    /// where the camera is this frame. When `lock_target` is `Some`, gently
    /// frames the locked-on enemy while strafing.
    pub fn update(&mut self, dt: f32, position: Vec3, facing: Vec3, moving: bool, lock_target: Option<Vec3>, collision: &CollisionWorld) -> FlyCamera {
        if self.first_person {
            let look = Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.cos() * self.yaw.sin(), self.pitch.sin());
            let head = position + Vec3::Z * FIRST_PERSON_HEIGHT;
            let mut eye = head + look * 0.25;
            if let Some(hit) = collision.ray(head, eye, true) {
                eye = head + look * (hit.distance - 0.1).max(0.0);
            }
            return FlyCamera::new(eye, self.yaw, self.pitch);
        }
        self.idle += dt;
        if let Some(target_pos) = lock_target {
            if self.idle > 0.15 {
                let to = target_pos - position;
                if Vec3::new(to.x, to.y, 0.0).length_squared() > 0.25 {
                    let want_yaw = to.y.atan2(to.x);
                    let mut d = want_yaw - self.yaw;
                    d = (d + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                    self.yaw += d * (1.0 - (-5.5 * dt).exp());
                }
            }
        } else if self.idle > RECENTER_AFTER && moving {
            let behind = facing.y.atan2(facing.x);
            let mut d = behind - self.yaw;
            d = (d + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            self.yaw += d * (1.0 - (-RECENTER_RATE * dt).exp());
        }
        let want = position + Vec3::Z * LOOK_HEIGHT;
        // follow smoothly, but never fall far behind
        let target = match self.target {
            Some(t) if t.distance(want) < 8.0 => t.lerp(want, 1.0 - (-12.0 * dt).exp()),
            _ => want,
        };
        self.target = Some(target);
        let look = Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.cos() * self.yaw.sin(), self.pitch.sin());
        let mut eye = target - look * self.distance;
        if let Some(hit) = collision.ray(target, eye, false) {
            eye = target - look * (hit.distance - WALL_MARGIN).max(0.3);
        }
        FlyCamera::new(eye, self.yaw, self.pitch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_on_the_stick_goes_where_the_camera_looks() {
        let mut play = Play::new(Vec3::Y, &Controls::default());
        play.game_keys = [Some(46), Some(57), Some(157), Some(44), Some(45), Some(47), Some(42)];
        let input = play.input(Keys { move_axis: [0.0, 1.0], jump: true, ..Default::default() }, None);
        assert!((input.world_stick - Vec3::Y).length() < 1e-5);
        // jumping presses the game's jump key (C)
        assert_eq!(input.keys, HashSet::from([46]));
        let input = play.input(Keys { move_axis: [1.0, 1.0], ..Default::default() }, None);
        assert!((input.world_stick.length() - 1.0).abs() < 1e-5);
        // right of +Y is +X
        assert!(input.world_stick.x > 0.0);
        // scripted camera yaw overrides orbit yaw so A/D orbits around boss arenas
        let scripted = play.input(Keys { move_axis: [1.0, 0.0], ..Default::default() }, Some(0.0));
        assert!((scripted.world_stick - Vec3::NEG_Y).length() < 1e-5);
    }

    #[test]
    fn walk_scales_stick_into_sneak_band_and_grimace_presses_jauge_key() {
        let mut play = Play::new(Vec3::Y, &Controls::default());
        play.game_keys = [Some(46), Some(57), Some(157), Some(44), Some(45), Some(47), Some(42)];
        let sneak = play.input(Keys { move_axis: [1.0, 1.0], walk: true, ..Default::default() }, None);
        let mag = (sneak.stick[0].hypot(sneak.stick[1])) * 100.0;
        assert!(mag > 10.0 && mag <= 40.0, "sneak force must sit inside Rayman's 10..40 tiptoe sneak band, got {mag}");
        assert!((sneak.world_stick.length() - WALK_STICK_SCALE).abs() < 1e-5);
        assert!(sneak.keys.contains(&42));
        let grim = play.input(Keys { grimace: true, ..Default::default() }, None);
        assert_eq!(grim.keys, HashSet::from([47]));
    }

    #[test]
    fn camera_cut_latches_movement_direction_until_release_or_steer() {
        let mut play = Play::new(Vec3::Y, &Controls::default());
        // Holding forward (+Y) with camera facing +Y (pi/2)
        let before = play.input(Keys { move_axis: [0.0, 1.0], ..Default::default() }, Some(std::f32::consts::FRAC_PI_2));
        assert!((before.world_stick - Vec3::Y).length() < 1e-4);
        // Sudden 180-degree camera cut to -Y while player keeps holding W:
        // movement must stay latched to +Y instead of walking Rayman backwards!
        let during = play.input(Keys { move_axis: [0.0, 1.0], ..Default::default() }, Some(-std::f32::consts::FRAC_PI_2));
        assert!((during.world_stick - Vec3::Y).length() < 1e-4, "camera cut must latch movement direction, got {:?}", during.world_stick);
        // Releasing stick releases the latch; pressing W again follows the new camera (-Y)
        let _ = play.input(Keys { move_axis: [0.0, 0.0], ..Default::default() }, Some(-std::f32::consts::FRAC_PI_2));
        let after = play.input(Keys { move_axis: [0.0, 1.0], ..Default::default() }, Some(-std::f32::consts::FRAC_PI_2));
        assert!((after.world_stick - Vec3::NEG_Y).length() < 1e-4);
    }

    #[test]
    fn middle_click_toggles_and_hold_releases_first_person_look() {
        let mut play = Play::new(Vec3::X, &Controls::default());
        play.game_keys = [Some(46), Some(57), Some(157), Some(44), Some(45), Some(47), Some(42)];
        // Quick click toggles on
        play.update_look_button(true, 0.016, Vec3::X, true);
        assert!(play.is_first_person());
        play.update_look_button(false, 0.016, Vec3::X, true);
        assert!(play.is_first_person(), "quick click keeps look mode active");
        let inp = play.input(Keys { move_axis: [1.0, 0.0], jump: true, ..Default::default() }, None);
        assert_eq!(inp.stick, [0.0, 0.0]);
        assert_eq!(inp.keys, HashSet::from([45]));
        // Second click toggles off
        play.update_look_button(true, 0.016, Vec3::X, true);
        assert!(!play.is_first_person());
        play.update_look_button(false, 0.016, Vec3::X, true);
        // Long hold enters on press and exits on release
        play.update_look_button(true, 0.016, Vec3::X, true);
        play.update_look_button(true, 0.4, Vec3::X, true);
        assert!(play.is_first_person());
        play.update_look_button(false, 0.016, Vec3::X, true);
        assert!(!play.is_first_person());
    }

    #[test]
    fn the_camera_stays_in_front_of_walls() {
        let mut play = Play::new(Vec3::X, &Controls::default());
        let world = CollisionWorld::default();
        let cam = play.update(0.016, Vec3::ZERO, Vec3::X, false, None, &world);
        // behind (−X) and above the character, looking at it
        assert!(cam.position.x < -4.0 && cam.position.z > LOOK_HEIGHT);
    }

    #[test]
    fn controller_stick_look_is_non_inverted_and_recenter_aligns_behind_rayman() {
        let mut play = Play::new(Vec3::Y, &Controls::default());
        let world = CollisionWorld::default();
        let base_yaw = play.yaw;
        let base_pitch = play.pitch;
        // Pushing Right Stick right (+X) and up (+Y) must turn right (yaw decreases) and look up (pitch increases)
        play.stick_look(1.0, 1.0, 0.1, 1.0, false);
        assert!(play.yaw < base_yaw - 0.15, "right stick right must turn camera right");
        assert!(play.pitch > base_pitch + 0.10, "right stick up must pitch camera up (non-inverted)");
        // Pushing Right Stick down (-Y) must pitch down
        let high_pitch = play.pitch;
        play.stick_look(0.0, -1.0, 0.2, 1.0, false);
        assert!(play.pitch < high_pitch - 0.20, "right stick down must pitch camera down (non-inverted)");
        // Inverted Y flips vertical pitch direction cleanly
        let inv_base = play.pitch;
        play.stick_look(0.0, 1.0, 0.15, 1.0, true);
        assert!(play.pitch < inv_base - 0.10, "invert_y=true must pitch down on stick up");
        // Recenter snaps cleanly behind Rayman's current facing (-X -> pi)
        play.recenter_behind(Vec3::NEG_X);
        let cam = play.update(0.016, Vec3::ZERO, Vec3::NEG_X, false, None, &world);
        assert!(cam.forward().x < -0.9, "recenter must align camera along Rayman's facing (-X), got {:?}", cam.forward());
    }

    #[test]
    fn scroll_zoom_past_min_enters_first_person_and_scroll_out_exits() {
        let mut play = Play::new(Vec3::X, &Controls::default());
        assert!(!play.is_first_person());
        // Scrolling in repeatedly hits minimum 3rd-person distance and jumps into 1st-person.
        for _ in 0..20 {
            play.zoom(50.0, true);
            if play.is_first_person() {
                break;
            }
        }
        assert!(play.is_first_person(), "scrolling in to maximum zoom must jump to first-person look mode");
        assert!((play.fp_zoom() - 1.0).abs() < 1e-4, "entering 1st person via scroll starts at 1x zoom");
        // Scrolling further in zooms telephoto cleanly.
        play.zoom(100.0, true);
        assert!(play.fp_zoom() > 1.2);
        // Scrolling out returns to 1x first, then pops back out to 3rd person.
        play.zoom(-500.0, true);
        assert!(play.is_first_person(), "first scroll out from telephoto stops at 1x");
        assert!((play.fp_zoom() - 1.0).abs() < 1e-4);
        play.zoom(-50.0, true);
        assert!(!play.is_first_person(), "scrolling out at 1x returns to third-person orbit camera");
        // When disallowed (e.g. scripted cutscene / Shock Rocket), scroll stays clamped in 3rd person.
        for _ in 0..30 {
            play.zoom(50.0, false);
        }
        assert!(!play.is_first_person());
    }
}
