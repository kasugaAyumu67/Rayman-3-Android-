//! Controles táctiles de Android.
//!
//! Las posiciones y tamaños son los del PNG de layout del diseño, medidos en píxeles:
//! el centro es una fracción del ancho (x) y del alto (y) de la pantalla, y el radio es
//! una fracción del alto. Cada dedo se sigue por separado con los eventos táctiles de
//! winit, así que varios botones se pueden pulsar a la vez. El resultado se escribe en el
//! mismo `GamepadFrame` que usa un mando, de modo que el juego no distingue las entradas.

use std::collections::{HashMap, HashSet};

use egui::{Color32, ColorImage, Painter, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use egui_winit::winit::event::TouchPhase;

use crate::gamepad::GamepadFrame;

/// Opacidad en reposo y al pulsar (los PNG del diseño ya traen su brillo).
const ALPHA_IDLE: f32 = 0.55;
const ALPHA_PRESSED: f32 = 0.95;
/// Arrastre de cámara: píxeles (en fracción del alto) que equivalen a la palanca completa.
const CAMERA_DRAG: f32 = 0.05;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Control {
    Jump,
    Roll,
    Punch,
    LockOn,
    Camera,
    FirstPerson,
    Pause,
}

struct Spec {
    control: Control,
    /// Centro: fracción del ancho (x) y del alto (y).
    center: [f32; 2],
    /// Radio: fracción del alto.
    radius: f32,
    png: &'static [u8],
}

/// Medidas del layout de diseño (PNG 2772×1280).
const BUTTONS: [Spec; 7] = [
    Spec { control: Control::Jump, center: [0.8557, 0.8328], radius: 0.0797, png: include_bytes!("../assets/touch/jump.png") },
    Spec { control: Control::Roll, center: [0.9307, 0.7453], radius: 0.0672, png: include_bytes!("../assets/touch/roll.png") },
    Spec { control: Control::Punch, center: [0.8593, 0.6469], radius: 0.0656, png: include_bytes!("../assets/touch/punch.png") },
    Spec { control: Control::LockOn, center: [0.7987, 0.7281], radius: 0.0516, png: include_bytes!("../assets/touch/lock_on.png") },
    Spec { control: Control::Camera, center: [0.1811, 0.6547], radius: 0.0578, png: include_bytes!("../assets/touch/camera.png") },
    Spec { control: Control::FirstPerson, center: [0.9055, 0.0891], radius: 0.0484, png: include_bytes!("../assets/touch/first_person.png") },
    Spec { control: Control::Pause, center: [0.9603, 0.0859], radius: 0.0516, png: include_bytes!("../assets/touch/pause.png") },
];

/// Joystick izquierdo: base abajo a la izquierda.
const STICK_CENTER: [f32; 2] = [0.1053, 0.8094];
const STICK_RADIUS: f32 = 0.1187;

/// Estado de los dedos entre frames.
pub struct TouchState {
    /// Posición actual de cada dedo, en puntos lógicos.
    touches: HashMap<u64, Pos2>,
    /// Dedo que mueve el joystick y dedo que arrastra la cámara.
    stick_id: Option<u64>,
    camera_id: Option<u64>,
    camera_last: Pos2,
    /// Tamaño de pantalla en puntos lógicos (para los eventos que llegan entre frames).
    screen: Vec2,
    /// Botones pulsados en este frame y en el anterior (para detectar flancos).
    pressed: HashSet<Control>,
    prev: HashSet<Control>,
    /// Joystick: x a la derecha, y hacia arriba, cada uno en `-1..=1`.
    stick: Vec2,
}

impl Default for TouchState {
    fn default() -> Self {
        Self {
            touches: HashMap::new(),
            stick_id: None,
            camera_id: None,
            camera_last: Pos2::ZERO,
            screen: Vec2::ZERO,
            pressed: HashSet::new(),
            prev: HashSet::new(),
            stick: Vec2::ZERO,
        }
    }
}

impl TouchState {
    /// Un evento táctil de winit (posición en puntos lógicos).
    pub fn on_touch(&mut self, id: u64, phase: TouchPhase, pos: Pos2) {
        match phase {
            TouchPhase::Started => {
                self.touches.insert(id, pos);
                if self.stick_id.is_none() && self.in_stick_zone(pos) {
                    self.stick_id = Some(id);
                } else if self.camera_id.is_none() && self.button_at(pos).is_none() {
                    self.camera_id = Some(id);
                    self.camera_last = pos;
                }
            }
            TouchPhase::Moved => {
                self.touches.insert(id, pos);
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touches.remove(&id);
                if self.stick_id == Some(id) {
                    self.stick_id = None;
                }
                if self.camera_id == Some(id) {
                    self.camera_id = None;
                }
            }
        }
    }

    /// Actualiza el estado con el tamaño de pantalla de este frame y mezcla los controles
    /// táctiles en `pad`. Con `enabled = false` (menús, mando conectado) no hace nada.
    pub fn frame(&mut self, screen: Rect, enabled: bool, pad: &mut GamepadFrame) {
        self.screen = screen.size();
        if !enabled {
            self.reset();
            return;
        }
        let h = self.screen.y;

        let pressed: HashSet<Control> = BUTTONS
            .iter()
            .filter(|b| {
                let c = self.px(b.center);
                let r = b.radius * h * 1.1;
                self.touches.values().any(|p| (*p - c).length() <= r)
            })
            .map(|b| b.control)
            .collect();
        self.pressed = pressed;

        self.stick = Vec2::ZERO;
        if let Some(p) = self.stick_id.and_then(|id| self.touches.get(&id).copied()) {
            let r = STICK_RADIUS * h;
            let d = (p - self.px(STICK_CENTER)) / r;
            let len = d.length();
            let d = if len > 1.0 { d / len } else { d };
            self.stick = Vec2::new(d.x, -d.y);
        }

        let mut cam = Vec2::ZERO;
        if let Some(p) = self.camera_id.and_then(|id| self.touches.get(&id).copied()) {
            let delta = p - self.camera_last;
            self.camera_last = p;
            let scale = CAMERA_DRAG * h;
            cam = Vec2::new((delta.x / scale).clamp(-1.0, 1.0), (-delta.y / scale).clamp(-1.0, 1.0));
        }

        if self.stick_id.is_some() {
            pad.left_stick = [self.stick.x, self.stick.y];
        }
        if self.camera_id.is_some() {
            pad.right_stick = [cam.x, cam.y];
        }
        let held = |c: Control| self.pressed.contains(&c);
        pad.jump |= held(Control::Jump);
        pad.shoot |= held(Control::Punch);
        pad.crouch |= held(Control::Roll);
        pad.strafe |= held(Control::LockOn);
        pad.look |= held(Control::FirstPerson);
        pad.start_pressed |= held(Control::Pause) && !self.prev.contains(&Control::Pause);
        pad.r3_pressed |= held(Control::Camera) && !self.prev.contains(&Control::Camera);
        pad.active_this_frame |= !self.pressed.is_empty() || self.stick_id.is_some() || self.camera_id.is_some();
        self.prev = self.pressed.clone();
    }

    /// Dibuja los controles en su posición y con su opacidad.
    pub fn draw(&self, painter: &Painter, icons: &Icons, screen: Rect) {
        let h = screen.height();
        let at = |c: [f32; 2]| screen.min + Vec2::new(c[0] * screen.width(), c[1] * h);

        let stick_alpha = if self.stick_id.is_some() { ALPHA_PRESSED } else { ALPHA_IDLE };
        let c = at(STICK_CENTER);
        let r = STICK_RADIUS * h;
        paint(painter, &icons.stick_base, Rect::from_center_size(c, Vec2::splat(r * 2.0)), stick_alpha);
        let knob = c + Vec2::new(self.stick.x, -self.stick.y) * (r * 0.5);
        paint(painter, &icons.stick_knob, Rect::from_center_size(knob, Vec2::splat(r * 0.9)), stick_alpha);

        for b in BUTTONS.iter() {
            let Some(tex) = icons.buttons.get(&b.control) else { continue };
            let alpha = if self.pressed.contains(&b.control) { ALPHA_PRESSED } else { ALPHA_IDLE };
            let rr = b.radius * h;
            paint(painter, tex, Rect::from_center_size(at(b.center), Vec2::splat(rr * 2.0)), alpha);
        }
    }

    fn px(&self, c: [f32; 2]) -> Pos2 {
        Pos2::new(c[0] * self.screen.x, c[1] * self.screen.y)
    }

    fn in_stick_zone(&self, p: Pos2) -> bool {
        (p - self.px(STICK_CENTER)).length() <= STICK_RADIUS * self.screen.y * 1.6
    }

    fn button_at(&self, p: Pos2) -> Option<Control> {
        BUTTONS
            .iter()
            .find(|b| (p - self.px(b.center)).length() <= b.radius * self.screen.y * 1.1)
            .map(|b| b.control)
    }

    fn reset(&mut self) {
        self.stick_id = None;
        self.camera_id = None;
        self.pressed.clear();
        self.prev.clear();
        self.stick = Vec2::ZERO;
    }
}

/// Texturas de los controles, cargadas una vez.
pub struct Icons {
    stick_base: TextureHandle,
    stick_knob: TextureHandle,
    buttons: HashMap<Control, TextureHandle>,
}

impl Icons {
    pub fn load(ctx: &egui::Context) -> Self {
        let buttons = BUTTONS
            .iter()
            .map(|b| (b.control, load_texture(ctx, &format!("touch-{:?}", b.control), b.png)))
            .collect();
        Self {
            stick_base: load_texture(ctx, "touch-stick-base", include_bytes!("../assets/touch/stick_base.png")),
            stick_knob: load_texture(ctx, "touch-stick-knob", include_bytes!("../assets/touch/stick_knob.png")),
            buttons,
        }
    }
}

fn paint(painter: &Painter, tex: &TextureHandle, rect: Rect, alpha: f32) {
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
    painter.image(tex.id(), rect, uv, Color32::WHITE.gamma_multiply(alpha));
}

fn load_texture(ctx: &egui::Context, name: &str, png: &[u8]) -> TextureHandle {
    let image = decode(png).unwrap_or_else(|| ColorImage::from_rgba_unmultiplied([1, 1], &[0, 0, 0, 0]));
    ctx.load_texture(name, image, TextureOptions::LINEAR)
}

fn decode(png: &[u8]) -> Option<ColorImage> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let (w, h) = (info.width as usize, info.height as usize);
    let rgba: Vec<u8> = match info.color_type {
        png::ColorType::Rgba => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgb => buf[..info.buffer_size()].chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        _ => return None,
    };
    Some(ColorImage::from_rgba_unmultiplied([w, h], &rgba))
}
