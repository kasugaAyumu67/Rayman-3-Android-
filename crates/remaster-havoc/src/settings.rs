//! Player settings, stored as TOML in the user's config folder
//! (`~/.config/remaster-havoc/settings.toml` on Linux).

use std::path::PathBuf;

use r3_data::sound::{LANG_DE, LANG_EN, LANG_ES, LANG_FR, LANG_IT, LangTag};
use serde::{Deserialize, Serialize};

use crate::rework::Rework;

/// Game language for menus, subtitles, in-game texts, and spoken voice lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    #[default]
    English,
    French,
    Spanish,
    Italian,
    German,
}

impl Language {
    #[allow(dead_code)]
    pub const ALL: [Language; 5] = [
        Language::English,
        Language::French,
        Language::Spanish,
        Language::Italian,
        Language::German,
    ];

    /// Native display name shown in Options.
    pub fn label(self) -> &'static str {
        match self {
            Language::English => "English",
            Language::French => "Français",
            Language::Spanish => "Español",
            Language::Italian => "Italiano",
            Language::German => "Deutsch",
        }
    }

    /// Name as stored in `fix.lvl`'s language table (`Fix::languages`).
    pub fn fix_name(self) -> &'static str {
        match self {
            Language::English => "English",
            Language::French => "French",
            Language::Spanish => "Spanish",
            Language::Italian => "Italian",
            Language::German => "German",
        }
    }

    /// 4-byte DARE `.HXC` localization tag for spoken voice streams.
    pub fn lang_tag(self) -> LangTag {
        match self {
            Language::English => LANG_EN,
            Language::French => LANG_FR,
            Language::Spanish => LANG_ES,
            Language::Italian => LANG_IT,
            Language::German => LANG_DE,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The game's data folder (`Gamedatabin`), or the game folder containing it.
    pub game_dir: Option<PathBuf>,
    /// Folder with reworked textures; unset means the default
    /// (`~/.local/share/remaster-havoc/rework` on Linux).
    pub rework_dir: Option<PathBuf>,
    pub language: Language,
    pub display: Display,
    pub audio: AudioSettings,
    pub mouse: MouseSettings,
    pub controller: ControllerSettings,
    pub keybinds: KeyBindings,
    pub updates: UpdateSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MouseSettings {
    /// Mouse camera / Look Mode / Shock Rocket sensitivity multiplier (`0.2..=3.0`).
    pub sensitivity: f32,
    /// Invert vertical mouse look & flight pitch.
    pub invert_y: bool,
    /// Invert horizontal mouse orbit yaw.
    pub invert_x: bool,
}

impl Default for MouseSettings {
    fn default() -> Self {
        Self { sensitivity: 1.0, invert_y: false, invert_x: false }
    }
}

/// Rebindable keyboard key covering printable keys, navigation, function keys, and modifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindKey {
    A, B, C, D, E, F, G, H, I, J, K, L, M,
    N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    Space, Tab, Enter, Backspace,
    Shift, Ctrl, Alt,
    ArrowUp, ArrowDown, ArrowLeft, ArrowRight,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    Minus, Equals, Comma, Period, Slash, Semicolon, OpenBracket, CloseBracket,
}

impl BindKey {
    pub fn label(self) -> &'static str {
        match self {
            Self::A => "A", Self::B => "B", Self::C => "C", Self::D => "D",
            Self::E => "E", Self::F => "F", Self::G => "G", Self::H => "H",
            Self::I => "I", Self::J => "J", Self::K => "K", Self::L => "L",
            Self::M => "M", Self::N => "N", Self::O => "O", Self::P => "P",
            Self::Q => "Q", Self::R => "R", Self::S => "S", Self::T => "T",
            Self::U => "U", Self::V => "V", Self::W => "W", Self::X => "X",
            Self::Y => "Y", Self::Z => "Z",
            Self::Num0 => "0", Self::Num1 => "1", Self::Num2 => "2", Self::Num3 => "3",
            Self::Num4 => "4", Self::Num5 => "5", Self::Num6 => "6", Self::Num7 => "7",
            Self::Num8 => "8", Self::Num9 => "9",
            Self::Space => "Space", Self::Tab => "Tab", Self::Enter => "Enter", Self::Backspace => "Backspace",
            Self::Shift => "Shift", Self::Ctrl => "Ctrl", Self::Alt => "Alt",
            Self::ArrowUp => "Up", Self::ArrowDown => "Down", Self::ArrowLeft => "Left", Self::ArrowRight => "Right",
            Self::F1 => "F1", Self::F2 => "F2", Self::F3 => "F3", Self::F4 => "F4",
            Self::F5 => "F5", Self::F6 => "F6", Self::F7 => "F7", Self::F8 => "F8",
            Self::F9 => "F9", Self::F10 => "F10", Self::F11 => "F11", Self::F12 => "F12",
            Self::Minus => "-", Self::Equals => "=", Self::Comma => ",", Self::Period => ".",
            Self::Slash => "/", Self::Semicolon => ";", Self::OpenBracket => "[", Self::CloseBracket => "]",
        }
    }

    pub fn to_egui_key(self) -> Option<egui::Key> {
        use egui::Key;
        Some(match self {
            Self::A => Key::A, Self::B => Key::B, Self::C => Key::C, Self::D => Key::D,
            Self::E => Key::E, Self::F => Key::F, Self::G => Key::G, Self::H => Key::H,
            Self::I => Key::I, Self::J => Key::J, Self::K => Key::K, Self::L => Key::L,
            Self::M => Key::M, Self::N => Key::N, Self::O => Key::O, Self::P => Key::P,
            Self::Q => Key::Q, Self::R => Key::R, Self::S => Key::S, Self::T => Key::T,
            Self::U => Key::U, Self::V => Key::V, Self::W => Key::W, Self::X => Key::X,
            Self::Y => Key::Y, Self::Z => Key::Z,
            Self::Num0 => Key::Num0, Self::Num1 => Key::Num1, Self::Num2 => Key::Num2, Self::Num3 => Key::Num3,
            Self::Num4 => Key::Num4, Self::Num5 => Key::Num5, Self::Num6 => Key::Num6, Self::Num7 => Key::Num7,
            Self::Num8 => Key::Num8, Self::Num9 => Key::Num9,
            Self::Space => Key::Space, Self::Tab => Key::Tab, Self::Enter => Key::Enter, Self::Backspace => Key::Backspace,
            Self::Shift | Self::Ctrl | Self::Alt => return None,
            Self::ArrowUp => Key::ArrowUp, Self::ArrowDown => Key::ArrowDown,
            Self::ArrowLeft => Key::ArrowLeft, Self::ArrowRight => Key::ArrowRight,
            Self::F1 => Key::F1, Self::F2 => Key::F2, Self::F3 => Key::F3, Self::F4 => Key::F4,
            Self::F5 => Key::F5, Self::F6 => Key::F6, Self::F7 => Key::F7, Self::F8 => Key::F8,
            Self::F9 => Key::F9, Self::F10 => Key::F10, Self::F11 => Key::F11, Self::F12 => Key::F12,
            Self::Minus => Key::Minus, Self::Equals => Key::Equals, Self::Comma => Key::Comma,
            Self::Period => Key::Period, Self::Slash => Key::Slash, Self::Semicolon => Key::Semicolon,
            Self::OpenBracket => Key::OpenBracket, Self::CloseBracket => Key::CloseBracket,
        })
    }

    pub fn from_egui_key(key: egui::Key) -> Option<Self> {
        use egui::Key;
        Some(match key {
            Key::A => Self::A, Key::B => Self::B, Key::C => Self::C, Key::D => Self::D,
            Key::E => Self::E, Key::F => Self::F, Key::G => Self::G, Key::H => Self::H,
            Key::I => Self::I, Key::J => Self::J, Key::K => Self::K, Key::L => Self::L,
            Key::M => Self::M, Key::N => Self::N, Key::O => Self::O, Key::P => Self::P,
            Key::Q => Self::Q, Key::R => Self::R, Key::S => Self::S, Key::T => Self::T,
            Key::U => Self::U, Key::V => Self::V, Key::W => Self::W, Key::X => Self::X,
            Key::Y => Self::Y, Key::Z => Self::Z,
            Key::Num0 => Self::Num0, Key::Num1 => Self::Num1, Key::Num2 => Self::Num2, Key::Num3 => Self::Num3,
            Key::Num4 => Self::Num4, Key::Num5 => Self::Num5, Key::Num6 => Self::Num6, Key::Num7 => Self::Num7,
            Key::Num8 => Self::Num8, Key::Num9 => Self::Num9,
            Key::Space => Self::Space, Key::Tab => Self::Tab, Key::Enter => Self::Enter, Key::Backspace => Self::Backspace,
            Key::ArrowUp => Self::ArrowUp, Key::ArrowDown => Self::ArrowDown,
            Key::ArrowLeft => Self::ArrowLeft, Key::ArrowRight => Self::ArrowRight,
            Key::F1 => Self::F1, Key::F2 => Self::F2, Key::F3 => Self::F3, Key::F4 => Self::F4,
            Key::F5 => Self::F5, Key::F6 => Self::F6, Key::F7 => Self::F7, Key::F8 => Self::F8,
            Key::F9 => Self::F9, Key::F10 => Self::F10, Key::F11 => Self::F11, Key::F12 => Self::F12,
            Key::Minus => Self::Minus, Key::Equals => Self::Equals, Key::Comma => Self::Comma,
            Key::Period => Self::Period, Key::Slash => Self::Slash, Key::Semicolon => Self::Semicolon,
            Key::OpenBracket => Self::OpenBracket, Key::CloseBracket => Self::CloseBracket,
            _ => return None,
        })
    }

    pub fn is_down(self, i: &egui::InputState) -> bool {
        match self {
            Self::Shift => i.modifiers.shift,
            Self::Ctrl => i.modifiers.ctrl,
            Self::Alt => i.modifiers.alt,
            other => other.to_egui_key().is_some_and(|k| i.key_down(k)),
        }
    }

    pub fn is_pressed(self, i: &egui::InputState) -> bool {
        match self {
            Self::Shift => i.modifiers.shift,
            Self::Ctrl => i.modifiers.ctrl,
            Self::Alt => i.modifiers.alt,
            other => other.to_egui_key().is_some_and(|k| i.key_pressed(k)),
        }
    }

    /// Captures the first newly pressed rebindable key (or Shift/Ctrl/Alt) from an `egui::InputState`.
    pub fn capture_from_egui(i: &egui::InputState) -> Option<Self> {
        for ev in &i.events {
            if let egui::Event::Key { key, pressed: true, repeat: false, .. } = ev {
                if *key == egui::Key::Escape {
                    return None;
                }
                if let Some(bk) = Self::from_egui_key(*key) {
                    return Some(bk);
                }
            }
        }
        if i.modifiers.shift {
            return Some(Self::Shift);
        }
        if i.modifiers.ctrl {
            return Some(Self::Ctrl);
        }
        if i.modifiers.alt {
            return Some(Self::Alt);
        }
        None
    }
}

/// Identifies one rebindable keyboard action shown in Controls settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindAction {
    MoveForward,
    MoveBack,
    MoveLeft,
    MoveRight,
    Jump,
    Shoot,
    Strafe,
    Crouch,
    Sneak,
    Grimace,
    Look,
    Quicksave,
    Quickload,
}

impl BindAction {
    pub const ALL: [BindAction; 13] = [
        Self::MoveForward,
        Self::MoveBack,
        Self::MoveLeft,
        Self::MoveRight,
        Self::Jump,
        Self::Shoot,
        Self::Strafe,
        Self::Crouch,
        Self::Sneak,
        Self::Grimace,
        Self::Look,
        Self::Quicksave,
        Self::Quickload,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MoveForward => "Move Forward",
            Self::MoveBack => "Move Back",
            Self::MoveLeft => "Move Left",
            Self::MoveRight => "Move Right",
            Self::Jump => "Jump / Helicopter",
            Self::Shoot => "Shoot / Charge Fist",
            Self::Strafe => "Strafe / Lock-on",
            Self::Crouch => "Crouch / Roll / Dive",
            Self::Sneak => "Sneak / Tiptoe",
            Self::Grimace => "Grimace (Black Lums)",
            Self::Look => "First-Person Look",
            Self::Quicksave => "Quicksave",
            Self::Quickload => "Quickload",
        }
    }

    pub fn mouse_note(self) -> &'static str {
        match self {
            Self::Shoot => " + Left Click",
            Self::Strafe => " + Right Click",
            Self::Look => " + Middle Click",
            _ => "",
        }
    }

    pub fn get(self, kb: &KeyBindings) -> BindKey {
        match self {
            Self::MoveForward => kb.move_forward,
            Self::MoveBack => kb.move_back,
            Self::MoveLeft => kb.move_left,
            Self::MoveRight => kb.move_right,
            Self::Jump => kb.jump,
            Self::Shoot => kb.shoot,
            Self::Strafe => kb.strafe,
            Self::Crouch => kb.crouch,
            Self::Sneak => kb.sneak,
            Self::Grimace => kb.grimace,
            Self::Look => kb.look,
            Self::Quicksave => kb.quicksave,
            Self::Quickload => kb.quickload,
        }
    }

    pub fn set(self, kb: &mut KeyBindings, key: BindKey) {
        match self {
            Self::MoveForward => kb.move_forward = key,
            Self::MoveBack => kb.move_back = key,
            Self::MoveLeft => kb.move_left = key,
            Self::MoveRight => kb.move_right = key,
            Self::Jump => kb.jump = key,
            Self::Shoot => kb.shoot = key,
            Self::Strafe => kb.strafe = key,
            Self::Crouch => kb.crouch = key,
            Self::Sneak => kb.sneak = key,
            Self::Grimace => kb.grimace = key,
            Self::Look => kb.look = key,
            Self::Quicksave => kb.quicksave = key,
            Self::Quickload => kb.quickload = key,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KeyBindings {
    pub move_forward: BindKey,
    pub move_back: BindKey,
    pub move_left: BindKey,
    pub move_right: BindKey,
    pub jump: BindKey,
    pub shoot: BindKey,
    pub strafe: BindKey,
    pub crouch: BindKey,
    pub sneak: BindKey,
    pub grimace: BindKey,
    pub look: BindKey,
    pub quicksave: BindKey,
    pub quickload: BindKey,
}

impl KeyBindings {
    pub fn wasd() -> Self {
        Self {
            move_forward: BindKey::W,
            move_back: BindKey::S,
            move_left: BindKey::A,
            move_right: BindKey::D,
            jump: BindKey::Space,
            shoot: BindKey::K,
            strafe: BindKey::Shift,
            crouch: BindKey::C,
            sneak: BindKey::Alt,
            grimace: BindKey::G,
            look: BindKey::F,
            quicksave: BindKey::F5,
            quickload: BindKey::F9,
        }
    }

    /// Standard French AZERTY movement preset (`Z Q S D`).
    pub fn azerty() -> Self {
        Self {
            move_forward: BindKey::Z,
            move_left: BindKey::Q,
            ..Self::wasd()
        }
    }
}

impl Default for KeyBindings {
    fn default() -> Self {
        Self::wasd()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdateSettings {
    /// Automatically check GitHub for newer Remaster Havoc releases on startup.
    pub check_on_startup: bool,
    /// When a newer release with a matching platform package is found, automatically
    /// download and install it in the background so it is ready on next restart.
    pub auto_update: bool,
}

impl Default for UpdateSettings {
    fn default() -> Self {
        Self { check_on_startup: true, auto_update: false }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ControllerSettings {
    /// Right-stick camera and Shock Rocket look sensitivity multiplier (`0.4..=2.2`).
    pub camera_sensitivity: f32,
    /// Radial stick deadzone (`0.05..=0.35`).
    pub deadzone: f32,
    /// Invert vertical Right Stick camera & Shock Rocket pitch.
    pub invert_y: bool,
    /// Enable controller force-feedback rumble on punches, hits, landings, and boosts.
    pub rumble: bool,
    /// Controller rumble intensity (`0.0..=1.0`).
    pub rumble_strength: f32,
}

impl Default for ControllerSettings {
    fn default() -> Self {
        Self {
            camera_sensitivity: 1.0,
            deadzone: 0.15,
            invert_y: false,
            rumble: true,
            rumble_strength: 0.75,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioSettings {
    pub master: f32,
    pub music: f32,
    pub sfx: f32,
    pub voice: f32,
    pub muted: bool,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self { master: 1.0, music: 0.8, sfx: 1.0, voice: 1.0, muted: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Display {
    pub fullscreen: bool,
    pub vsync: bool,
    /// Size of menus and text relative to the default.
    pub ui_scale: f32,
    /// Classic 2003 graphics preset: switches off all modern shaders,
    /// dynamic point lights, character shadow maps, tessellation, and post-FX
    /// at once (toggled anytime in-game with `F1`) without forgetting the
    /// individual modern preferences below.
    pub classic_graphics: bool,
    /// Modern looks for the materials listed in `materials.toml` (water, plants and cloth in the wind);
    /// off draws every material as the original did.
    pub modern_materials: bool,
    /// Small ripples now and then on modern water, as from insects or drips.
    pub ambient_ripples: bool,
    /// Characters cast shadows on the level.
    pub character_shadows: bool,
    /// The levels' lights shine on the level for real, per pixel.
    pub dynamic_lights: bool,
    /// How many of the nearest lights cast shadows.
    pub light_shadows: LightShadows,
    /// Characters follow their scripts (their AI) instead of just playing one animation.
    pub character_ai: bool,
    /// Lightweight top-right framerate & frame-time HUD counter (`F3` anytime).
    pub show_fps: bool,
    /// NVIDIA DLSS Super Resolution / DLAA mode (auto-falls back to native 4× MSAA + FXAA if unavailable).
    pub dlss: DlssMode,
    /// Gameplay vertical field of view in degrees (`50..=105`, default `65`).
    pub fov_deg: f32,
    /// Optional frame rate cap (Main Menu also caps gently at 120 FPS when VSync is off).
    pub fps_cap: FpsCap,
    /// Overall Remastered visual quality preset (`Low`, `Medium`, `High`, `Ultra`).
    pub quality: GraphicsQuality,
    /// Internal render resolution scale (`0.50..=1.00`, used when DLSS is off/unavailable).
    pub render_scale: f32,
}

/// Optional frame-rate ceiling when VSync is disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpsCap {
    #[default]
    Off,
    Fps60,
    Fps120,
    Fps144,
    Fps240,
}

impl FpsCap {
    pub fn limit_hz(self) -> Option<u32> {
        match self {
            Self::Off => None,
            Self::Fps60 => Some(60),
            Self::Fps120 => Some(120),
            Self::Fps144 => Some(144),
            Self::Fps240 => Some(240),
        }
    }
}

/// Remastered visual quality preset scaling AO/SSR, god rays, shell grass layers, and scatter distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsQuality {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl GraphicsQuality {
    pub fn godrays_enabled(self) -> bool {
        matches!(self, Self::High | Self::Ultra)
    }

    pub fn ssr_multiplier(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.45,
            Self::High => 1.0,
            Self::Ultra => 1.15,
        }
    }

    pub fn scatter_distance_scale(self) -> f32 {
        match self {
            Self::Low => 0.45,
            Self::Medium => 0.72,
            Self::High => 1.0,
            Self::Ultra => 1.35,
        }
    }

    pub fn shell_layer_fraction(self) -> f32 {
        match self {
            Self::Low => 0.35,
            Self::Medium => 0.65,
            Self::High => 1.0,
            Self::Ultra => 1.0,
        }
    }

    /// Applies recommended per-feature defaults when the player clicks a quality preset.
    pub fn apply_to(self, d: &mut Display) {
        d.quality = self;
        match self {
            Self::Low => {
                d.light_shadows = LightShadows::Off;
                d.ambient_ripples = false;
            }
            Self::Medium => {
                d.light_shadows = LightShadows::Few;
                d.ambient_ripples = true;
            }
            Self::High => {
                d.light_shadows = LightShadows::Few;
                d.ambient_ripples = true;
            }
            Self::Ultra => {
                d.light_shadows = LightShadows::Many;
                d.ambient_ripples = true;
            }
        }
    }
}

/// NVIDIA DLSS Super Resolution / DLAA quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DlssMode {
    /// Native resolution 4× MSAA + FXAA (no temporal upscaling).
    Off,
    /// Native resolution NVIDIA DLAA (AI anti-aliasing, highest clarity).
    Dlaa,
    /// 67% render scale (1.5× upscale) — crispest upscaled image quality.
    #[default]
    Quality,
    /// 58% render scale (1.72× upscale) — balanced clarity and speed.
    Balanced,
    /// 50% render scale (2.0× upscale) — high performance.
    Performance,
    /// 33% render scale (3.0× upscale) — maximum performance.
    UltraPerformance,
}

impl DlssMode {
    pub fn from_cli(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "dlaa" | "native" => Some(Self::Dlaa),
            "quality" | "q" => Some(Self::Quality),
            "balanced" | "bal" | "b" => Some(Self::Balanced),
            "performance" | "perf" | "p" => Some(Self::Performance),
            "ultra" | "ultraperformance" | "ultra_performance" | "ultra-performance" | "up" => {
                Some(Self::UltraPerformance)
            }
            _ => None,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Dlaa => "DLAA",
            Self::Quality => "Quality",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
            Self::UltraPerformance => "Ultra Perf",
        }
    }

    /// Standard DLSS render scale factor relative to display resolution.
    pub fn scale(self) -> f32 {
        match self {
            Self::Off | Self::Dlaa => 1.0,
            Self::Quality => 2.0 / 3.0,
            Self::Balanced => 0.58,
            Self::Performance => 0.5,
            Self::UltraPerformance => 1.0 / 3.0,
        }
    }

    /// NGX `NVSDK_NGX_PerfQuality_Value` enum integer.
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
    pub fn ngx_perf_quality(self) -> i32 {
        match self {
            Self::Off | Self::Dlaa => 5,          // NVSDK_NGX_PerfQuality_Value_DLAA
            Self::Quality => 2,                    // NVSDK_NGX_PerfQuality_Value_MaxQuality
            Self::Balanced => 1,                   // NVSDK_NGX_PerfQuality_Value_Balanced
            Self::Performance => 0,                // NVSDK_NGX_PerfQuality_Value_MaxPerf
            Self::UltraPerformance => 3,           // NVSDK_NGX_PerfQuality_Value_UltraPerformance
        }
    }

    /// Recommended DLSS 4 Transformer render preset (`NVSDK_NGX_DLSS_Hint_Render_Preset`).
    /// Preset K for DLAA/Quality/Balanced, Preset M for Performance, Preset L for Ultra Performance.
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
    pub fn ngx_preset(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Dlaa | Self::Quality | Self::Balanced => 11, // Preset K (Transformer)
            Self::Performance => 13,                            // Preset M (Transformer Perf)
            Self::UltraPerformance => 12,                       // Preset L (Transformer Ultra Perf)
        }
    }

    /// Fallback render dimensions (even dimensions, minimum 32×32) if NGX optimal-settings query isn't used.
    pub fn fallback_render_size(self, output: (u32, u32)) -> (u32, u32) {
        if !self.is_enabled() || matches!(self, Self::Dlaa) {
            return (output.0.max(1), output.1.max(1));
        }
        let s = self.scale();
        let rw = (((output.0 as f32 * s).round() as u32) & !1).clamp(32, output.0.max(32));
        let rh = (((output.1 as f32 * s).round() as u32) & !1).clamp(32, output.1.max(32));
        (rw, rh)
    }
}

/// How many lights cast shadows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LightShadows {
    Off,
    #[default]
    Few,
    Many,
}

impl LightShadows {
    /// Lights with a shadow map at once.
    pub fn slots(self) -> usize {
        match self {
            LightShadows::Off => 0,
            LightShadows::Few => 3,
            LightShadows::Many => crate::render::lights::MAX_SLOTS,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            game_dir: None,
            rework_dir: None,
            language: Language::default(),
            display: Display::default(),
            audio: AudioSettings::default(),
            mouse: MouseSettings::default(),
            controller: ControllerSettings::default(),
            keybinds: KeyBindings::default(),
            updates: UpdateSettings::default(),
        }
    }
}

impl Display {
    /// Whether modern shaders, water, grass shells, tessellation, and post-FX are active.
    pub fn effective_modern(&self) -> bool {
        !self.classic_graphics && self.modern_materials
    }

    /// Whether real-time character drop shadows are active.
    /// Original 2003 Rayman 3 rendered real-time character shadows (`DynamicShadows`),
    /// while the modern static world/foliage sun cascade stays gated on `effective_modern()`.
    pub fn effective_character_shadows(&self) -> bool {
        self.classic_graphics || self.character_shadows
    }

    /// Whether real-time diffuse level point lights are active.
    /// Classic 2003 mode uses lightweight unshadowed diffuse sector lights (`effective_light_shadow_slots() == 0`)
    /// so moving SPOs and lamp-lit rooms retain 3D shading without modern shadow cubes or PBR specular.
    pub fn effective_dynamic_lights(&self) -> bool {
        self.classic_graphics || self.dynamic_lights
    }

    /// Active point-light shadow cube slots (zero in Classic 2003 mode or when lights are off).
    pub fn effective_light_shadow_slots(&self) -> usize {
        if !self.classic_graphics && self.effective_dynamic_lights() {
            self.light_shadows.slots()
        } else {
            0
        }
    }
}

impl Default for Display {
    fn default() -> Self {
        Self {
            fullscreen: false,
            vsync: true,
            ui_scale: 1.0,
            classic_graphics: false,
            modern_materials: true,
            ambient_ripples: true,
            character_shadows: true,
            dynamic_lights: true,
            light_shadows: LightShadows::default(),
            character_ai: true,
            show_fps: !cfg!(target_os = "android"),
            dlss: DlssMode::default(),
            fov_deg: 65.0,
            fps_cap: FpsCap::default(),
            quality: GraphicsQuality::default(),
            render_scale: 1.0,
        }
    }
}

fn path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("remaster-havoc").join("settings.toml"))
}

impl Settings {
    pub fn rework(&self) -> Rework {
        Rework::new(self.rework_dir.clone().unwrap_or_else(Rework::default_root))
    }

    pub fn sanitize(&mut self) {
        let clamp_finite = |v: f32, default: f32, lo: f32, hi: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { default }
        };
        self.display.ui_scale = clamp_finite(self.display.ui_scale, 1.0, 0.75, 2.0);
        self.display.fov_deg = clamp_finite(self.display.fov_deg, 65.0, 50.0, 105.0);
        self.display.render_scale = clamp_finite(self.display.render_scale, 1.0, 0.50, 1.0);
        self.audio.master = clamp_finite(self.audio.master, 1.0, 0.0, 1.0);
        self.audio.music = clamp_finite(self.audio.music, 0.8, 0.0, 1.0);
        self.audio.sfx = clamp_finite(self.audio.sfx, 1.0, 0.0, 1.0);
        self.audio.voice = clamp_finite(self.audio.voice, 1.0, 0.0, 1.0);
        self.mouse.sensitivity = clamp_finite(self.mouse.sensitivity, 1.0, 0.2, 3.0);
        self.controller.camera_sensitivity = clamp_finite(self.controller.camera_sensitivity, 1.0, 0.4, 2.2);
        self.controller.deadzone = clamp_finite(self.controller.deadzone, 0.15, 0.05, 0.35);
        self.controller.rumble_strength = clamp_finite(self.controller.rumble_strength, 0.75, 0.0, 1.0);
    }

    pub fn load() -> Self {
        let Some(path) = path() else { return Self::default() };
        let mut settings = match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                log::warn!("{}: {e}; using defaults", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        };
        settings.sanitize();
        settings
    }

    pub fn save(&self) {
        let Some(path) = path() else { return };
        let Ok(text) = toml::to_string_pretty(self) else {
            log::warn!("could not serialize settings to TOML");
            return;
        };
        let tmp = path.with_extension("toml.tmp");
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|_| std::fs::write(&tmp, text))
            .and_then(|_| std::fs::rename(&tmp, &path));
        if let Err(e) = result {
            let _ = std::fs::remove_file(&tmp);
            log::warn!("could not save {}: {e}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_languages_map_to_distinct_fix_names_and_hxc_tags() {
        let mut names = std::collections::HashSet::new();
        let mut tags = std::collections::HashSet::new();
        for lang in Language::ALL {
            assert!(!lang.label().is_empty());
            assert!(names.insert(lang.fix_name()));
            assert!(tags.insert(lang.lang_tag()));
        }
        assert_eq!(names.len(), 5);
        assert_eq!(tags.len(), 5);
    }

    #[test]
    fn classic_graphics_overrides_modern_pillars_without_losing_preferences() {
        let mut d = Display::default();
        assert!(!d.classic_graphics);
        assert!(d.effective_modern());
        assert!(d.effective_character_shadows());
        assert!(d.effective_dynamic_lights());
        assert!(d.effective_light_shadow_slots() > 0);

        d.classic_graphics = true;
        assert!(!d.effective_modern());
        assert!(d.effective_character_shadows(), "Classic 2003 mode keeps authentic character drop shadows");
        assert!(d.effective_dynamic_lights(), "Classic 2003 mode keeps unshadowed diffuse sector lights");
        assert_eq!(d.effective_light_shadow_slots(), 0, "Classic 2003 mode disables modern point-light shadow cubes");

        // Switching back restores every configured modern preference intact.
        d.classic_graphics = false;
        assert!(d.effective_modern());
        assert!(d.effective_character_shadows());
        assert!(d.effective_dynamic_lights());
        assert_eq!(d.effective_light_shadow_slots(), d.light_shadows.slots());
    }

    #[test]
    fn dlss_modes_parse_and_scale_sensibly() {
        assert_eq!(DlssMode::from_cli("off"), Some(DlssMode::Off));
        assert_eq!(DlssMode::from_cli("dlaa"), Some(DlssMode::Dlaa));
        assert_eq!(DlssMode::from_cli("quality"), Some(DlssMode::Quality));
        assert_eq!(DlssMode::from_cli("balanced"), Some(DlssMode::Balanced));
        assert_eq!(DlssMode::from_cli("perf"), Some(DlssMode::Performance));
        assert_eq!(DlssMode::from_cli("ultra"), Some(DlssMode::UltraPerformance));
        assert_eq!(DlssMode::from_cli("bogus"), None);

        assert_eq!(DlssMode::Dlaa.fallback_render_size((2560, 1440)), (2560, 1440));
        assert_eq!(DlssMode::Quality.fallback_render_size((2560, 1440)), (1706, 960));
        assert_eq!(DlssMode::Performance.fallback_render_size((2560, 1440)), (1280, 720));
    }

    #[test]
    fn sanitize_clamps_corrupt_and_nan_settings() {
        let mut s = Settings::default();
        s.display.ui_scale = f32::NAN;
        s.audio.master = 9.0;
        s.audio.music = -3.0;
        s.audio.sfx = f32::INFINITY;
        s.controller.camera_sensitivity = 0.0;
        s.controller.deadzone = f32::NEG_INFINITY;
        s.sanitize();
        assert_eq!(s.display.ui_scale, 1.0);
        assert_eq!(s.audio.master, 1.0);
        assert_eq!(s.audio.music, 0.0);
        assert_eq!(s.audio.sfx, 1.0);
        assert_eq!(s.controller.camera_sensitivity, 0.4);
        assert_eq!(s.controller.deadzone, 0.15);
    }

    #[test]
    fn legacy_surface_relief_key_in_settings_toml_is_ignored_cleanly() {
        let raw = r#"
[display]
fullscreen = true
modern_materials = true
surface_relief = "displacement"
dlss = "dlaa"
"#;
        let parsed: Settings = toml::from_str(raw).expect("old settings.toml with surface_relief must still parse");
        assert!(parsed.display.fullscreen);
        assert!(parsed.display.modern_materials);
        assert_eq!(parsed.display.dlss, DlssMode::Dlaa);
        assert_eq!(parsed.display.fov_deg, 65.0);
        assert_eq!(parsed.display.quality, GraphicsQuality::High);
        assert_eq!(parsed.display.render_scale, 1.0);
        assert_eq!(parsed.display.fps_cap, FpsCap::Off);
        assert_eq!(parsed.mouse.sensitivity, 1.0);
        assert!(parsed.controller.rumble);
        assert_eq!(parsed.keybinds, KeyBindings::wasd());
    }

    #[test]
    fn keybinds_presets_and_new_display_controls_round_trip() {
        let mut s = Settings::default();
        s.keybinds = KeyBindings::azerty();
        assert_eq!(s.keybinds.move_forward, BindKey::Z);
        assert_eq!(s.keybinds.move_left, BindKey::Q);
        s.display.fov_deg = 85.0;
        s.display.fps_cap = FpsCap::Fps144;
        s.display.render_scale = 0.75;
        GraphicsQuality::Low.apply_to(&mut s.display);
        assert_eq!(s.display.light_shadows, LightShadows::Off);
        assert!(!s.display.ambient_ripples);
        s.mouse.sensitivity = 1.6;
        s.mouse.invert_y = true;
        s.controller.invert_y = true;
        s.controller.rumble_strength = 0.5;

        let encoded = toml::to_string_pretty(&s).unwrap();
        let mut decoded: Settings = toml::from_str(&encoded).unwrap();
        decoded.sanitize();
        assert_eq!(decoded, s);

        // Out-of-bounds values clamp cleanly on sanitize.
        decoded.display.fov_deg = 200.0;
        decoded.display.render_scale = 0.10;
        decoded.mouse.sensitivity = 99.0;
        decoded.controller.rumble_strength = -5.0;
        decoded.sanitize();
        assert_eq!(decoded.display.fov_deg, 105.0);
        assert_eq!(decoded.display.render_scale, 0.50);
        assert_eq!(decoded.mouse.sensitivity, 3.0);
        assert_eq!(decoded.controller.rumble_strength, 0.0);
    }
}
