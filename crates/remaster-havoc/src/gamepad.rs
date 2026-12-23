//! Controller / gamepad support using `gilrs` (SDL GameControllerDB mappings
//! across DualSense, DualShock 4, Xbox, Switch Pro, and generic USB/BT pads).
//!
//! Gameplay layout follows original Rayman 3 (PS2 / Xbox / GameCube):
//! - Left Stick (analog): Move, tiptoe-sneak on light tilt, strafe
//! - Right Stick: Updated modern 360° free-orbit camera (non-inverted)
//! - D-Pad Up / Down: Camera distance (zoom in/out; past min enters 1st-person Look Mode; fly speed in Free Cam)
//! - D-Pad Left: Toggle Free Camera mode (`P`)
//! - D-Pad Right: Toggle Classic 2003 ↔ Remastered graphics (`F1`)
//! - Shock Rocket: Left or Right Stick direct steering (non-inverted, zero roll)
//! - Cross / A (`South`): Jump / Helicopter / Confirm
//! - Square / X (`West`): Shoot / Charge Fist / Launch & Detonate Shock Rocket
//! - Circle / B (`East`): Grimace / Show HUD / Cancel & Back
//! - Triangle / Y (`North`): First-Person Look Mode (toggle or hold)
//! - R1 / R2 (`RB / RT`): Strafe / Lock-on / Align (Zoom In in Look Mode)
//! - L1 / L2 (`LB / LT`): Crouch / Roll / Dive (Zoom Out in Look Mode)
//! - R3 (`RightThumb`): Recenter camera behind Rayman
//! - Select / Create / View: Photo Mode (original `Action_TakePicture`)
//! - Start / Options / Menu: Pause Menu / Skip Credits

use std::time::{Duration, Instant};

use gilrs::ev::filter::{axis_dpad_to_button, Filter, Jitter};
use gilrs::ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks};
use gilrs::{Axis, Button, EventType, Gamepad, GamepadId, Gilrs, GilrsBuilder, MappingSource};

use crate::settings::ControllerSettings;

/// Tactile dual-motor haptic pulse requested by gameplay events.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RumblePulse {
    /// Low-frequency (heavy / left) motor intensity (`0.0..=1.0`).
    pub low: f32,
    /// High-frequency (crisp / right) motor intensity (`0.0..=1.0`).
    pub high: f32,
    /// Duration in milliseconds (`40..=600`).
    pub duration_ms: u32,
}

/// Initial delay (seconds) before held D-pad/stick menu navigation repeats.
const NAV_REPEAT_DELAY: f32 = 0.36;
/// Repeat period (seconds) while holding a menu navigation direction.
const NAV_REPEAT_PERIOD: f32 = 0.11;

/// Which style of face-button labels matches the connected controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControllerKind {
    #[default]
    Generic,
    PlayStation,
    Xbox,
    Nintendo,
}

impl ControllerKind {
    pub fn from_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("dualsense")
            || lower.contains("dualshock")
            || lower.contains("playstation")
            || lower.contains("sony")
            || lower.contains("ps3")
            || lower.contains("ps4")
            || lower.contains("ps5")
        {
            Self::PlayStation
        } else if lower.contains("xbox") || lower.contains("xinput") || lower.contains("microsoft") {
            Self::Xbox
        } else if lower.contains("nintendo") || lower.contains("switch") || lower.contains("pro controller") || lower.contains("joy-con") {
            Self::Nintendo
        } else {
            Self::Generic
        }
    }
}

/// Snapshot of controller state for a single frame (held states + edge triggers).
#[derive(Debug, Clone, Copy, Default)]
pub struct GamepadFrame {
    pub connected: bool,
    pub kind: ControllerKind,
    /// True if any stick deflection or button press occurred this frame.
    pub active_this_frame: bool,
    /// Left stick (radial deadzone + curve, analog movement only): `[right, up]`, each `-1..=1`.
    pub left_stick: [f32; 2],
    /// Right stick (radial deadzone + camera curve): `[right, up]`, each `-1..=1` (non-inverted).
    pub right_stick: [f32; 2],
    /// Held D-Pad directions for smooth camera distance / Free Cam speed adjustment.
    pub dpad_up: bool,
    pub dpad_down: bool,
    /// Edge-triggered D-Pad shortcuts: Left = Free Camera (`P`), Right = Classic/Remastered (`F1`).
    pub dpad_left_pressed: bool,
    pub dpad_right_pressed: bool,
    /// Held gameplay buttons (original Rayman 3 layout).
    pub jump: bool,
    pub shoot: bool,
    pub grimace: bool,
    pub look: bool,
    pub strafe: bool,
    pub crouch: bool,
    /// Analog zoom / vertical flight values (`0..=1`): R1/R2 = in/up, L1/L2 = out/down.
    pub zoom_in: f32,
    pub zoom_out: f32,
    /// Edge-triggered buttons for menus, Photo Mode, Pause, and camera recenter.
    pub start_pressed: bool,
    pub select_pressed: bool,
    pub south_pressed: bool,
    pub east_pressed: bool,
    pub west_pressed: bool,
    pub north_pressed: bool,
    pub r3_pressed: bool,
    pub l1_pressed: bool,
    pub r1_pressed: bool,
    /// Edge + repeat menu navigation pulses from D-Pad or Left Stick.
    pub nav_up: bool,
    pub nav_down: bool,
    pub nav_left: bool,
    pub nav_right: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct PrevButtons {
    start: bool,
    select: bool,
    south: bool,
    east: bool,
    west: bool,
    north: bool,
    r3: bool,
    l1: bool,
    r1: bool,
    dpad_left: bool,
    dpad_right: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct NavRepeater {
    dir: [i8; 2],
    timer: f32,
    repeating: bool,
}

impl NavRepeater {
    fn update(&mut self, dir: [i8; 2], dt: f32) -> [i8; 2] {
        if dir == [0, 0] {
            self.dir = [0, 0];
            self.timer = 0.0;
            self.repeating = false;
            return [0, 0];
        }
        if dir != self.dir {
            self.dir = dir;
            self.timer = NAV_REPEAT_DELAY;
            self.repeating = false;
            return dir;
        }
        self.timer -= dt;
        if self.timer <= 0.0 {
            self.repeating = true;
            self.timer = NAV_REPEAT_PERIOD;
            return dir;
        }
        [0, 0]
    }
}

/// Manages `gilrs` hotplugging, active controller selection, radial deadzones,
/// and edge/repeat detection.
pub struct GamepadManager {
    gilrs: Option<Gilrs>,
    active: Option<GamepadId>,
    active_name: Option<String>,
    active_kind: ControllerKind,
    prev: PrevButtons,
    nav: NavRepeater,
    active_rumble: Option<Effect>,
    rumble_until: Option<Instant>,
    last_rumble_at: Option<Instant>,
}

/// Filters out Linux pseudo-joysticks such as RGB LED controllers, motion-sensor
/// subdevices (accelerometer/gyro), and standalone touchpads so only real
/// gamepads are selected.
pub fn is_real_gamepad_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    !(lower.contains("motion sensors")
        || lower.contains("touchpad")
        || lower.contains("led controller")
        || lower.contains("accelerometer")
        || lower.contains("gyroscope")
        || lower.contains("consumer control")
        || lower.contains("headset"))
}

fn is_usable_gamepad(gp: &Gamepad<'_>) -> bool {
    if !gp.is_connected() || !is_real_gamepad_name(gp.name()) {
        return false;
    }
    // Prefer SDL-mapped or driver-mapped gamepads, or any controller exposing a South face button.
    gp.mapping_source() != MappingSource::None || gp.button_code(Button::South).is_some()
}

/// Radial deadzone with smooth rescaling to `0..=1` (preserves full 360° analog
/// angles and light-tilt stealth walking without cardinal snapping).
pub fn radial_deadzone(x: f32, y: f32, deadzone: f32) -> [f32; 2] {
    if !x.is_finite() || !y.is_finite() {
        return [0.0, 0.0];
    }
    let dz = deadzone.clamp(0.02, 0.45);
    let mag = x.hypot(y);
    if mag <= dz {
        return [0.0, 0.0];
    }
    let scaled = ((mag - dz) / (1.0 - dz)).clamp(0.0, 1.0);
    [x / mag * scaled, y / mag * scaled]
}

/// Mild power curve for Left Stick movement: preserves precise light-tilt
/// tiptoe sneaking (`0.10..0.40`) while reaching full run cleanly at the rim.
pub fn move_stick_curve(x: f32, y: f32, deadzone: f32) -> [f32; 2] {
    let [dx, dy] = radial_deadzone(x, y, deadzone);
    let mag = dx.hypot(dy);
    if mag <= 1e-5 {
        return [0.0, 0.0];
    }
    let curved = mag.powf(1.25);
    [dx / mag * curved, dy / mag * curved]
}

/// Smooth quadratic-blended curve for Right Stick camera & Shock Rocket aim:
/// gentle fine control near center, brisk turn rate at full deflection.
pub fn camera_stick_curve(x: f32, y: f32, deadzone: f32) -> [f32; 2] {
    let [dx, dy] = radial_deadzone(x, y, deadzone);
    let mag = dx.hypot(dy);
    if mag <= 1e-5 {
        return [0.0, 0.0];
    }
    let curved = 0.35 * mag + 0.65 * mag * mag;
    [dx / mag * curved, dy / mag * curved]
}

fn trigger_value(gp: &Gamepad<'_>, btn: Button, axis: Axis) -> f32 {
    let from_btn = gp.button_data(btn).map_or(0.0, |d| d.value().clamp(0.0, 1.0));
    let from_axis = gp.axis_data(axis).map_or(0.0, |d| {
        let v = d.value();
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    });
    let pressed = if gp.is_pressed(btn) { 1.0 } else { 0.0 };
    from_btn.max(from_axis).max(if from_btn > 0.0 || from_axis > 0.0 { 0.0 } else { pressed })
}

impl GamepadManager {
    pub fn new() -> Self {
        let gilrs = match GilrsBuilder::new()
            .with_default_filters(false)
            .set_update_state(false)
            .set_axis_to_btn(0.30, 0.20)
            .build()
        {
            Ok(g) => Some(g),
            Err(e) => {
                log::warn!("gamepad init failed (keyboard/mouse still available): {e}");
                None
            }
        };
        let mut mgr = Self {
            gilrs,
            active: None,
            active_name: None,
            active_kind: ControllerKind::Generic,
            prev: PrevButtons::default(),
            nav: NavRepeater::default(),
            active_rumble: None,
            rumble_until: None,
            last_rumble_at: None,
        };
        mgr.pick_initial_gamepad();
        mgr
    }

    /// Immediately halts any playing force-feedback rumble effect on the active gamepad.
    pub fn stop_rumble(&mut self) {
        if let Some(effect) = self.active_rumble.take() {
            let _ = effect.stop();
        }
        self.rumble_until = None;
    }

    /// Triggers a bounded one-shot dual-motor haptic rumble pulse on the active
    /// controller when force feedback is supported and enabled in `ControllerSettings`.
    pub fn rumble(&mut self, pulse: RumblePulse, settings: &ControllerSettings) {
        if !settings.rumble {
            self.stop_rumble();
            return;
        }
        let strength = settings.rumble_strength.clamp(0.0, 1.0);
        if strength <= 0.01 {
            self.stop_rumble();
            return;
        }
        let low = (pulse.low.clamp(0.0, 1.0) * strength * 65535.0).round() as u16;
        let high = (pulse.high.clamp(0.0, 1.0) * strength * 65535.0).round() as u16;
        if low == 0 && high == 0 {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.last_rumble_at {
            let min_gap_ms = if pulse.low >= 0.55 { 25 } else { 50 };
            if now.duration_since(prev).as_millis() < min_gap_ms {
                return;
            }
        }
        let Some(id) = self.active else { return };
        let dur_ms = pulse.duration_ms.clamp(40, 600);
        let dur = Ticks::from_ms(dur_ms);
        // Stop any previous effect before starting a new one so motors never accumulate or stick.
        self.stop_rumble();
        let Some(gilrs) = self.gilrs.as_mut() else { return };
        if !gilrs.gamepad(id).is_ff_supported() {
            return;
        }
        let mut builder = EffectBuilder::new();
        // `EffectBuilder` defaults to `Repeat::Infinitely`; always bound to `Repeat::For(dur)`!
        builder.repeat(Repeat::For(dur));
        if low > 0 {
            builder.add_effect(BaseEffect {
                kind: BaseEffectType::Strong { magnitude: low },
                scheduling: Replay { play_for: dur, ..Default::default() },
                ..Default::default()
            });
        }
        if high > 0 {
            builder.add_effect(BaseEffect {
                kind: BaseEffectType::Weak { magnitude: high },
                scheduling: Replay { play_for: dur, ..Default::default() },
                ..Default::default()
            });
        }
        if let Ok(effect) = builder.gamepads(&[id]).finish(gilrs) {
            let _ = effect.play();
            self.active_rumble = Some(effect);
            self.rumble_until = Some(now + Duration::from_millis(dur_ms as u64 + 25));
            self.last_rumble_at = Some(now);
        }
    }

    /// Name of the currently active connected controller, if any.
    pub fn connected_name(&self) -> Option<&str> {
        self.active_name.as_deref()
    }

    fn pick_initial_gamepad(&mut self) {
        let Some(gilrs) = self.gilrs.as_ref() else { return };
        let best = gilrs
            .gamepads()
            .filter(|(_, gp)| is_usable_gamepad(gp))
            .max_by_key(|(_, gp)| match gp.mapping_source() {
                MappingSource::SdlMappings => 3,
                MappingSource::Driver => 2,
                MappingSource::None => 1,
            });
        if let Some((id, gp)) = best {
            let name = gp.name().to_owned();
            let kind = ControllerKind::from_name(&name);
            log::info!("gamepad connected: {name} ({kind:?}, mapping={:?})", gp.mapping_source());
            self.active = Some(id);
            self.active_name = Some(name);
            self.active_kind = kind;
        }
    }

    /// Polls all pending `gilrs` events and returns this frame's controller snapshot.
    pub fn poll(&mut self, dt: f32, settings: &ControllerSettings) -> GamepadFrame {
        // Explicit belt-and-suspenders motor shutoff when disabled or once the pulse duration elapses.
        if !settings.rumble
            || settings.rumble_strength <= 0.01
            || self.rumble_until.is_some_and(|until| Instant::now() >= until)
        {
            self.stop_rumble();
        }
        let Some(gilrs) = self.gilrs.as_mut() else {
            return GamepadFrame::default();
        };
        let jitter = Jitter { threshold: 0.004 };
        let mut hotplug_changed = false;
        while let Some(ev) = gilrs
            .next_event()
            .filter_ev(&axis_dpad_to_button, gilrs)
            .filter_ev(&jitter, gilrs)
        {
            if ev.is_dropped() {
                continue;
            }
            gilrs.update(&ev);
            let gp = gilrs.gamepad(ev.id);
            match ev.event {
                EventType::Connected => {
                    if is_usable_gamepad(&gp) {
                        let name = gp.name().to_owned();
                        let kind = ControllerKind::from_name(&name);
                        log::info!("gamepad connected: {name} ({kind:?})");
                        if self.active.is_none() {
                            self.active = Some(ev.id);
                            self.active_name = Some(name);
                            self.active_kind = kind;
                        }
                    }
                    hotplug_changed = true;
                }
                EventType::Disconnected => {
                    if self.active == Some(ev.id) {
                        log::info!("gamepad disconnected: {}", self.active_name.as_deref().unwrap_or("unknown"));
                        self.active = None;
                        self.active_name = None;
                        self.active_kind = ControllerKind::Generic;
                        self.prev = PrevButtons::default();
                    }
                    hotplug_changed = true;
                }
                EventType::ButtonPressed(_, _) => {
                    if is_usable_gamepad(&gp) && self.active != Some(ev.id) {
                        let name = gp.name().to_owned();
                        let kind = ControllerKind::from_name(&name);
                        log::info!("gamepad switched to: {name} ({kind:?})");
                        self.active = Some(ev.id);
                        self.active_name = Some(name);
                        self.active_kind = kind;
                        self.prev = PrevButtons::default();
                    }
                }
                EventType::AxisChanged(_, val, _) if val.abs() > 0.35 => {
                    if is_usable_gamepad(&gp) && self.active != Some(ev.id) {
                        let name = gp.name().to_owned();
                        let kind = ControllerKind::from_name(&name);
                        log::info!("gamepad switched to: {name} ({kind:?})");
                        self.active = Some(ev.id);
                        self.active_name = Some(name);
                        self.active_kind = kind;
                        self.prev = PrevButtons::default();
                    }
                }
                _ => {}
            }
        }
        gilrs.inc();

        if hotplug_changed || self.active.is_some_and(|id| !gilrs.gamepad(id).is_connected()) {
            if self.active.is_some_and(|id| !gilrs.gamepad(id).is_connected()) {
                self.active = None;
                self.active_name = None;
                self.active_kind = ControllerKind::Generic;
                self.prev = PrevButtons::default();
            }
            if self.active.is_none() {
                self.pick_initial_gamepad();
            }
        }

        let Some(id) = self.active else {
            self.nav.update([0, 0], dt);
            return GamepadFrame::default();
        };
        let gp = self.gilrs.as_ref().unwrap().gamepad(id);
        let dz = settings.deadzone.clamp(0.05, 0.35);

        let raw_lx = gp.value(Axis::LeftStickX);
        let raw_ly = gp.value(Axis::LeftStickY);
        let raw_rx = gp.value(Axis::RightStickX);
        let raw_ry = gp.value(Axis::RightStickY);

        let left_stick = move_stick_curve(raw_lx, raw_ly, dz);
        let right_stick = camera_stick_curve(raw_rx, raw_ry, dz);

        let dpad_up = gp.is_pressed(Button::DPadUp);
        let dpad_down = gp.is_pressed(Button::DPadDown);
        let dpad_left = gp.is_pressed(Button::DPadLeft);
        let dpad_right = gp.is_pressed(Button::DPadRight);
        let dpad_x = (dpad_right as i8) - (dpad_left as i8);
        let dpad_y = (dpad_up as i8) - (dpad_down as i8);

        let south = gp.is_pressed(Button::South);
        let west = gp.is_pressed(Button::West);
        let east = gp.is_pressed(Button::East);
        let north = gp.is_pressed(Button::North);
        let l1 = gp.is_pressed(Button::LeftTrigger);
        let r1 = gp.is_pressed(Button::RightTrigger);
        let l2_val = trigger_value(&gp, Button::LeftTrigger2, Axis::LeftZ);
        let r2_val = trigger_value(&gp, Button::RightTrigger2, Axis::RightZ);
        let l2 = l2_val >= 0.25 || gp.is_pressed(Button::LeftTrigger2);
        let r2 = r2_val >= 0.25 || gp.is_pressed(Button::RightTrigger2);
        let start = gp.is_pressed(Button::Start);
        let select = gp.is_pressed(Button::Select);
        let r3 = gp.is_pressed(Button::RightThumb);

        let nav_dir = [
            if dpad_x != 0 {
                dpad_x
            } else if raw_lx > 0.55 {
                1
            } else if raw_lx < -0.55 {
                -1
            } else {
                0
            },
            if dpad_y != 0 {
                dpad_y
            } else if raw_ly > 0.55 {
                1
            } else if raw_ly < -0.55 {
                -1
            } else {
                0
            },
        ];
        let nav_pulse = self.nav.update(nav_dir, dt);

        let prev = self.prev;
        self.prev = PrevButtons {
            start,
            select,
            south,
            east,
            west,
            north,
            r3,
            l1,
            r1,
            dpad_left,
            dpad_right,
        };

        let any_btn = south || west || east || north || l1 || r1 || l2 || r2 || start || select || r3 || dpad_x != 0 || dpad_y != 0;
        let active_this_frame = any_btn
            || left_stick[0].abs() > 1e-3
            || left_stick[1].abs() > 1e-3
            || right_stick[0].abs() > 1e-3
            || right_stick[1].abs() > 1e-3;

        GamepadFrame {
            connected: true,
            kind: self.active_kind,
            active_this_frame,
            left_stick,
            right_stick,
            dpad_up,
            dpad_down,
            dpad_left_pressed: dpad_left && !prev.dpad_left,
            dpad_right_pressed: dpad_right && !prev.dpad_right,
            jump: south,
            shoot: west,
            grimace: east,
            look: north,
            strafe: r1 || r2,
            crouch: l1 || l2,
            zoom_in: if r1 { 1.0 } else { r2_val },
            zoom_out: if l1 { 1.0 } else { l2_val },
            start_pressed: start && !prev.start,
            select_pressed: select && !prev.select,
            south_pressed: south && !prev.south,
            east_pressed: east && !prev.east,
            west_pressed: west && !prev.west,
            north_pressed: north && !prev.north,
            r3_pressed: r3 && !prev.r3,
            l1_pressed: l1 && !prev.l1,
            r1_pressed: r1 && !prev.r1,
            nav_up: nav_pulse[1] > 0,
            nav_down: nav_pulse[1] < 0,
            nav_left: nav_pulse[0] < 0,
            nav_right: nav_pulse[0] > 0,
        }
    }
}

impl Drop for GamepadManager {
    fn drop(&mut self) {
        self.stop_rumble();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_deadzone_filters_drift_and_rescales_smoothly() {
        assert_eq!(radial_deadzone(0.08, -0.09, 0.15), [0.0, 0.0]);
        let [x, y] = radial_deadzone(0.575, 0.0, 0.15);
        assert!((x - 0.5).abs() < 1e-4 && y.abs() < 1e-6);
        let [dx, dy] = move_stick_curve(0.32, 0.0, 0.15);
        // Light stick tilt must sit inside Rayman's 0.10..0.40 tiptoe sneak band
        assert!(dx > 0.10 && dx < 0.40 && dy.abs() < 1e-6, "got [{dx}, {dy}]");
        let [cx, cy] = camera_stick_curve(0.0, 1.0, 0.15);
        assert!(cx.abs() < 1e-6 && (cy - 1.0).abs() < 1e-5);
    }

    #[test]
    fn filters_out_motion_sensors_and_led_controllers_but_accepts_real_pads() {
        assert!(!is_real_gamepad_name("RGB LED Controller"));
        assert!(!is_real_gamepad_name("Sony Interactive Entertainment DualSense Wireless Controller Motion Sensors"));
        assert!(!is_real_gamepad_name("Sony Interactive Entertainment DualSense Wireless Controller Touchpad"));
        assert!(is_real_gamepad_name("Sony Interactive Entertainment DualSense Wireless Controller"));
        assert_eq!(
            ControllerKind::from_name("Sony Interactive Entertainment DualSense Wireless Controller"),
            ControllerKind::PlayStation
        );
        assert_eq!(ControllerKind::from_name("Xbox Wireless Controller"), ControllerKind::Xbox);
        assert_eq!(ControllerKind::from_name("Nintendo Switch Pro Controller"), ControllerKind::Nintendo);
    }

    #[test]
    fn nav_repeater_fires_immediately_then_repeats_after_delay() {
        let mut nav = NavRepeater::default();
        assert_eq!(nav.update([0, -1], 0.016), [0, -1]);
        assert_eq!(nav.update([0, -1], 0.10), [0, 0]);
        assert_eq!(nav.update([0, -1], 0.30), [0, -1]);
        assert_eq!(nav.update([0, -1], 0.05), [0, 0]);
        assert_eq!(nav.update([0, -1], 0.07), [0, -1]);
        assert_eq!(nav.update([0, 0], 0.016), [0, 0]);
        assert_eq!(nav.update([0, 1], 0.016), [0, 1]);
    }
}
