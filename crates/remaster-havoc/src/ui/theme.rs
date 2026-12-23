//! Look of the menus: a night palette with one warm accent. Fonts come from
//! the font roles (see `crate::fonts`): built in are Lilita One for titles and
//! Inter for text (both SIL Open Font License, see assets/fonts).

use egui::{Color32, FontData, FontDefinitions, FontFamily, FontId};

use crate::fonts::{FontSet, Role};

pub const NIGHT: Color32 = Color32::from_rgb(0x1e, 0x14, 0x33); // background
pub const NIGHT_DEEP: Color32 = Color32::from_rgb(0x13, 0x0c, 0x22); // background, bottom
pub const DUSK: Color32 = Color32::from_rgb(0x2e, 0x21, 0x50); // surfaces
pub const DUSK_HI: Color32 = Color32::from_rgb(0x3b, 0x2c, 0x63); // hovered surface
pub const ACCENT: Color32 = Color32::from_rgb(0xff, 0xc8, 0x45); // selection, primary actions
pub const EMERALD: Color32 = Color32::from_rgb(0x63, 0xd4, 0x9b); // ready, complete
pub const MIST: Color32 = Color32::from_rgb(0xec, 0xe6, 0xf7); // text
pub const LILAC: Color32 = Color32::from_rgb(0x9c, 0x92, 0xb8); // secondary text
pub const BERRY: Color32 = Color32::from_rgb(0xf2, 0x54, 0x5b); // errors, destructive

/// The font of a role at a size.
pub fn role_font(role: Role, size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(role.key().into()))
}

pub fn display(size: f32) -> FontId {
    role_font(Role::MenuTitle, size)
}

pub fn semibold(size: f32) -> FontId {
    role_font(Role::MenuTextBold, size)
}

pub fn body(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

/// Makes the role fonts available to the menus (again, after they changed).
pub fn install_fonts(ctx: &egui::Context, set: &FontSet) {
    let mut fonts = FontDefinitions::default();
    // egui's own fonts stay behind each role as fallbacks for missing characters
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    for role in Role::ALL {
        let name = format!("role-{}", role.key());
        let bytes = set.get(role).bytes.as_ref().clone();
        fonts.font_data.insert(name.clone(), FontData::from_owned(bytes).into());
        let family: Vec<String> = std::iter::once(name).chain(fallback.iter().cloned()).collect();
        if role == Role::MenuText {
            fonts.families.insert(FontFamily::Proportional, family.clone());
        }
        fonts.families.insert(FontFamily::Name(role.key().into()), family);
    }
    ctx.set_fonts(fonts);
}

pub fn install_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        use egui::TextStyle;
        style.text_styles.insert(TextStyle::Body, body(17.0));
        style.text_styles.insert(TextStyle::Button, semibold(16.5));
        style.text_styles.insert(TextStyle::Small, body(14.0));
        style.text_styles.insert(TextStyle::Heading, display(34.0));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(14.5));
        style.spacing.item_spacing = egui::vec2(12.0, 10.0);
        style.spacing.button_padding = egui::vec2(16.0, 8.0);
        style.spacing.interact_size.y = 34.0;
        style.spacing.slider_width = 230.0;

        let v = &mut style.visuals;
        *v = egui::Visuals::dark();
        v.override_text_color = Some(MIST);
        v.panel_fill = NIGHT;
        v.window_fill = NIGHT;
        v.extreme_bg_color = NIGHT_DEEP;
        v.faint_bg_color = DUSK;
        v.selection.bg_fill = ACCENT.gamma_multiply(0.85);
        v.selection.stroke.color = NIGHT;
        v.hyperlink_color = ACCENT;
        let radius = egui::CornerRadius::same(10);
        for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
            w.corner_radius = radius;
            w.bg_stroke = egui::Stroke::NONE;
        }
        v.widgets.noninteractive.bg_stroke = egui::Stroke::NONE;
        v.widgets.inactive.weak_bg_fill = DUSK;
        v.widgets.inactive.bg_fill = DUSK;
        v.widgets.hovered.weak_bg_fill = DUSK_HI;
        v.widgets.hovered.bg_fill = DUSK_HI;
        v.widgets.active.weak_bg_fill = DUSK_HI;
        v.widgets.active.bg_fill = ACCENT;
        v.widgets.inactive.fg_stroke.color = MIST;
        v.widgets.hovered.fg_stroke.color = MIST;
        v.widgets.active.fg_stroke.color = NIGHT;
    });
}

/// A filled button in the accent colour, for the main action of a page.
pub fn primary_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(egui::Button::new(egui::RichText::new(text).color(NIGHT).font(semibold(16.5))).fill(ACCENT))
}

/// Compact pill with a coloured status dot.
pub fn status_pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::NONE
        .fill(DUSK.gamma_multiply(0.9))
        .stroke(egui::Stroke::new(1.0, color.gamma_multiply(0.45)))
        .corner_radius(14.0)
        .inner_margin(egui::Margin::symmetric(12, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                let (dot, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, color);
                ui.label(egui::RichText::new(text).font(semibold(13.0)).color(color));
            });
        });
}

/// On/off switch.
pub fn toggle(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let size = egui::vec2(50.0, 26.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let t = ui.ctx().animate_bool_responsive(resp.id, *on);
    let track = lerp_color(DUSK_HI, ACCENT, t);
    let track = if resp.hovered() { track.gamma_multiply(1.15) } else { track };
    ui.painter().rect_filled(rect, 13.0, track);
    let r = 9.5;
    let x = egui::lerp((rect.left() + 13.0)..=(rect.right() - 13.0), t);
    ui.painter().circle_filled(egui::pos2(x, rect.center().y), r, lerp_color(LILAC, NIGHT, t));
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Switch, true, *on, ""));
    resp
}

/// A compact row of choices, one of them selected.
pub fn segmented<T: PartialEq + Copy>(ui: &mut egui::Ui, value: &mut T, choices: &[(&str, T)]) -> egui::Response {
    let mut changed = false;
    let inner = egui::Frame::new().fill(DUSK).corner_radius(10.0).inner_margin(3.0).show(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.spacing_mut().button_padding = egui::vec2(9.0, 4.0);
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            for (label, v) in choices {
                let sel = *value == *v;
                let text = egui::RichText::new(*label).font(semibold(13.5)).color(if sel { NIGHT } else { MIST });
                let button = egui::Button::new(text)
                    .fill(if sel { ACCENT } else { Color32::TRANSPARENT })
                    .corner_radius(7.0)
                    .min_size(egui::vec2(0.0, 26.0));
                if ui.add(button).clicked() && !sel {
                    *value = *v;
                    changed = true;
                }
            }
        });
    });
    let mut resp = inner.response;
    if changed {
        resp.mark_changed();
    }
    resp
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

/// Soft glowing dot that marks the active menu entry.
pub fn glow_dot(painter: &egui::Painter, center: egui::Pos2, radius: f32, pulse: f32) {
    for i in (1..=10).rev() {
        let t = i as f32 / 10.0;
        painter.circle_filled(center, radius * (1.0 + 2.6 * t) * pulse, ACCENT.gamma_multiply(0.05 * (1.0 - t) + 0.01));
    }
    painter.circle_filled(center, radius, ACCENT);
    painter.circle_filled(center + egui::vec2(-radius * 0.3, -radius * 0.3), radius * 0.35, Color32::from_rgb(0xff, 0xf3, 0xc8));
}

pub fn group_digits(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}
