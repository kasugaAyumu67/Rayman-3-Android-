//! Widescreen gameplay HUD and on-screen game text overlay (`JffTxt_*`).
//!
//! Draws cleanly at any aspect ratio (16:9, 16:10, 21:9):
//! - Rayman's health bar (top-left, hidden during `cinemascope` cutscenes),
//! - targeted/damaged enemy health bar (top-center),
//! - score, combo badge, and freed cages counter (top-right),
//! - script-driven `JffTxt_Affiche` subtitles/banners mapped onto a centered
//!   16:9 safe frame,
//! - subtle "Progress saved" toast when `SAV2_AutoSaveOnDisk` fires, and
//! - full-screen fade veil (`LaunchAGO(262)`).

use std::collections::HashMap;

use egui::epaint::{Mesh, Vertex as EguiVertex};
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use glam::Mat4;
use r3_data::level::memory::Ptr;
use r3_sim::{CineComboHud, HudSnapshot, TextAlign};

use crate::ui::theme::{ACCENT, BERRY, LILAC, MIST, NIGHT_DEEP, body, display, semibold};

/// Decoded RGBA texture for a script-driven 2D HUD sprite (`LaunchAGO(125)`).
pub struct HudSpriteImage {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Draws gameplay HUD, script `JffTxt` overlays, save toast, cutscene skip
/// prompt, and screen fade.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    painter: &egui::Painter,
    screen: Rect,
    hud: &HudSnapshot,
    playing: bool,
    cinemascope: bool,
    saved_toast_alpha: f32,
    skip_hint: Option<(bool, &str)>,
    fp_zoom: Option<f32>,
    sprite_textures: &HashMap<Ptr, egui::TextureHandle>,
    view_proj: Option<Mat4>,
) {
    // 0. Floating 3D world-space score popups (`LaunchAGO(10027)`) projected to screen.
    if let Some(vp) = view_proj {
        if !hud.score_popups.is_empty() {
            draw_score_popups(painter, screen, hud, vp);
        }
    }

    // 1. Gameplay status bars (only while playing and not in a letterboxed cutscene).
    if playing && !cinemascope {
        if let (Some(reticle), Some(vp)) = (hud.turret_reticle, view_proj) {
            draw_turret_reticle(painter, screen, reticle, vp);
        }
        draw_health_bar(painter, screen, hud);
        draw_powerup_bar(painter, screen, hud);
        draw_bonus_gauge(painter, screen, hud);
        draw_target_bar(painter, screen, hud);
        draw_score_and_cages(painter, screen, hud);
    }

    // 1b. Cutscene score & combo meter tutorial (`LaunchAGO(10028/10029)` —
    // shown during cinemascope or when scaled up for Murfy's combo tutorial in
    // `intro_15`; during normal play `draw_score_and_cages` renders the HUD).
    if let Some(combo) = hud.cine_combo_hud {
        if cinemascope || combo.scale > 22.0 {
            draw_cine_combo_hud(painter, screen, combo);
        }
    }

    // 2. Script-driven 2D HUD sprites (`LaunchAGO(125)`) and `JffTxt_Affiche`
    // text overlays (mapped onto a centered 16:9 safe frame).
    let safe = safe_16_9_rect(screen);
    for s in &hud.sprites {
        if s.alpha <= 0.01 {
            continue;
        }
        // When our crisp widescreen first-person zoom meter is active, suppress
        // `StdCamer`'s legacy 4:3 blue slider bar (slot -110).
        if fp_zoom.is_some() && s.slot == -110 {
            continue;
        }
        // Do not clamp percentage coords: scripts slide sprites in/out from off-screen
        // (e.g. `GlobalActorModel.rule[6..7]` cage medallion) and swap min/max to
        // mirror UV quadrants (`x0 > x1` or `y0 > y1`).
        let full_screen = s.min_pct[0] <= 0.5 && s.min_pct[1] <= 0.5 && s.max_pct[0] >= 99.5 && s.max_pct[1] >= 99.5;
        let frame = if full_screen { screen } else { safe };
        let x0 = frame.min.x + (s.min_pct[0] / 100.0) * frame.width();
        let y0 = frame.min.y + (s.min_pct[1] / 100.0) * frame.height();
        let x1 = frame.min.x + (s.max_pct[0] / 100.0) * frame.width();
        let y1 = frame.min.y + (s.max_pct[1] / 100.0) * frame.height();
        let rect = Rect::from_two_pos(Pos2::new(x0, y0), Pos2::new(x1, y1));
        if rect.width() < 1.5 || rect.height() < 1.5 || !rect.intersects(screen) {
            continue;
        }
        if let Some(tex) = s.material.and_then(|p| sprite_textures.get(&p)) {
            let (u0, u1) = if x0 <= x1 { (0.0, 1.0) } else { (1.0, 0.0) };
            let (v0, v1) = if y0 <= y1 { (0.0, 1.0) } else { (1.0, 0.0) };
            let a = (s.alpha * 255.0).round().clamp(0.0, 255.0) as u8;
            let color = Color32::from_rgba_unmultiplied(255, 255, 255, a);
            let mut mesh = Mesh::with_texture(tex.id());
            mesh.vertices.push(EguiVertex { pos: rect.left_top(), uv: Pos2::new(u0, v0), color });
            mesh.vertices.push(EguiVertex { pos: rect.right_top(), uv: Pos2::new(u1, v0), color });
            mesh.vertices.push(EguiVertex { pos: rect.right_bottom(), uv: Pos2::new(u1, v1), color });
            mesh.vertices.push(EguiVertex { pos: rect.left_bottom(), uv: Pos2::new(u0, v1), color });
            mesh.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
            painter.add(egui::Shape::mesh(mesh));
        } else if s.material.is_none() {
            let a = (s.alpha * 185.0).round().clamp(0.0, 220.0) as u8;
            painter.rect_filled(rect, CornerRadius::same(12), Color32::from_rgba_unmultiplied(16, 12, 32, a));
        }
    }

    if !hud.texts.is_empty() {
        for t in &hud.texts {
            // Suppress `StdCamer`'s legacy 4:3 `-`, `+`, and `xN.N` zoom labels
            // (slots 3, 4, 5) while our centered zoom meter is shown.
            if fp_zoom.is_some() && matches!(t.slot, 3 | 4 | 5) {
                continue;
            }
            let x = safe.min.x + (t.pos[0] / 1000.0).clamp(0.03, 0.97) * safe.width();
            let y = safe.min.y + (t.pos[1] / 1000.0).clamp(0.05, 0.95) * safe.height();
            let align = match t.align {
                TextAlign::Left => Align2::LEFT_CENTER,
                TextAlign::Center => Align2::CENTER_CENTER,
                TextAlign::Right => Align2::RIGHT_CENTER,
            };
            // Rayman 3 passes sizes around 10..40 in `pos.z`; scale gently so
            // both 10pt menu labels and 38pt subtitles stay crisp.
            let norm_size = if t.size > 20.0 { t.size * 0.55 } else { t.size * 1.4 };
            let px = (norm_size * (safe.height() / 540.0)).clamp(15.0, 34.0);
            let a = (t.alpha * 255.0).round().clamp(0.0, 255.0) as u8;
            let color = Color32::from_rgba_unmultiplied(t.color[0], t.color[1], t.color[2], a);
            let shadow = Color32::from_rgba_unmultiplied(8, 6, 16, (a as f32 * 0.85) as u8);
            let font = if px >= 25.0 { display(px) } else { semibold(px) };
            painter.text(Pos2::new(x + 2.0, y + 2.0), align, &t.text, font.clone(), shadow);
            painter.text(Pos2::new(x, y), align, &t.text, font, color);
        }
    }

    if let Some(zoom) = fp_zoom {
        draw_fp_zoom_meter(painter, screen, zoom);
    }

    // 3. Subtle save indicator toast in the bottom-right corner.
    let mut bottom_right_y = screen.max.y - 46.0;
    if saved_toast_alpha > 0.01 {
        let a = (saved_toast_alpha.clamp(0.0, 1.0) * 235.0) as u8;
        let bg = Color32::from_rgba_unmultiplied(NIGHT_DEEP.r(), NIGHT_DEEP.g(), NIGHT_DEEP.b(), (a as f32 * 0.8) as u8);
        let fg = Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), a);
        let pill = Rect::from_min_size(Pos2::new(screen.max.x - 168.0, bottom_right_y), Vec2::new(148.0, 28.0));
        painter.rect_filled(pill, CornerRadius::same(14), bg);
        painter.text(pill.center(), Align2::CENTER_CENTER, "Progress saved", body(13.0), fg);
        bottom_right_y -= 36.0;
    }

    // 3b. Cutscene / intro flight skip prompt.
    if let Some((skipping, prompt)) = skip_hint {
        let label = if skipping { "Skipping…" } else { prompt };
        let galley = painter.layout_no_wrap(label.to_owned(), semibold(12.5), MIST);
        let width = (galley.size().x + 28.0).max(112.0);
        let bg = if skipping {
            Color32::from_rgba_unmultiplied(44, 28, 72, 225)
        } else {
            Color32::from_rgba_unmultiplied(NIGHT_DEEP.r(), NIGHT_DEEP.g(), NIGHT_DEEP.b(), 195)
        };
        let fg = if skipping { ACCENT } else { MIST };
        let border = if skipping {
            Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 180)
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 50)
        };
        let pill = Rect::from_min_size(Pos2::new(screen.max.x - width - 20.0, bottom_right_y), Vec2::new(width, 28.0));
        painter.rect_filled(pill, CornerRadius::same(14), bg);
        painter.rect_stroke(pill, CornerRadius::same(14), Stroke::new(1.0, border), egui::StrokeKind::Inside);
        painter.text(pill.center(), Align2::CENTER_CENTER, label, semibold(12.5), fg);
    }

    // 4. Full-screen fade veil (`LaunchAGO(262)`).
    if hud.screen_fade > 0.005 {
        let a = (hud.screen_fade.clamp(0.0, 1.0) * 255.0) as u8;
        painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, a));
    }
}

fn safe_16_9_rect(screen: Rect) -> Rect {
    let target_aspect = 16.0 / 9.0;
    let cur_aspect = screen.width() / screen.height().max(1.0);
    if cur_aspect > target_aspect {
        let w = screen.height() * target_aspect;
        let x0 = screen.center().x - w * 0.5;
        Rect::from_min_size(Pos2::new(x0, screen.min.y), Vec2::new(w, screen.height()))
    } else {
        screen
    }
}

fn draw_cine_combo_hud(painter: &egui::Painter, screen: Rect, combo: CineComboHud) {
    let safe = safe_16_9_rect(screen);
    let scale = (combo.scale / 20.0).clamp(0.65, 2.5);
    let w = 248.0 * scale;
    let h = if combo.combo_active { 62.0 * scale } else { 44.0 * scale };
    let x = safe.min.x + (combo.x_pct / 100.0).clamp(0.02, 0.92) * safe.width();
    let y = safe.min.y + (combo.y_pct / 100.0).clamp(0.04, 0.88) * safe.height();
    let card = Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h));

    let bg = Color32::from_rgba_unmultiplied(20, 14, 38, 220);
    let border = if combo.flash > 0.05 || combo.pulsing || combo.combo_active {
        Color32::from_rgba_unmultiplied(255, 214, 96, 225)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 55)
    };
    let rounding = CornerRadius::same((12.0 * scale).round().clamp(8.0, 24.0) as u8);
    painter.rect_filled(card, rounding, bg);
    painter.rect_stroke(card, rounding, Stroke::new(if combo.pulsing { 2.5 } else { 1.5 }, border), egui::StrokeKind::Inside);

    let pad_x = 12.0 * scale;
    painter.text(
        Pos2::new(card.min.x + pad_x, card.min.y + 13.0 * scale),
        Align2::LEFT_CENTER,
        "SCORE",
        semibold((11.0 * scale).clamp(11.0, 22.0)),
        LILAC,
    );
    let score_col = if combo.flash > 0.15 {
        Color32::from_rgb(255, 240, 160)
    } else {
        ACCENT
    };
    painter.text(
        Pos2::new(card.max.x - pad_x, card.min.y + 13.0 * scale),
        Align2::RIGHT_CENTER,
        format!("{}", combo.score.round() as i32),
        semibold((15.0 * scale).clamp(15.0, 30.0)),
        score_col,
    );

    let bar_y0 = card.min.y + 27.0 * scale;
    let bar_y1 = card.min.y + 38.0 * scale;
    let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + pad_x, bar_y0), Pos2::new(card.max.x - pad_x, bar_y1));
    let inner_r = CornerRadius::same((5.0 * scale).round().clamp(4.0, 12.0) as u8);
    painter.rect_filled(bar_bg, inner_r, Color32::from_rgba_unmultiplied(255, 255, 255, 28));
    let fill_ratio = if combo.combo_active { combo.combo_fill.clamp(0.0, 1.0) } else { 0.0 };
    if fill_ratio > 0.0 {
        let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * fill_ratio, bar_bg.max.y));
        let col = if combo.flash > 0.2 {
            Color32::from_rgb(255, 244, 150)
        } else {
            Color32::from_rgb(255, 186, 56)
        };
        painter.rect_filled(fill, inner_r, col);
    }

    if combo.combo_active {
        let badge = if combo.combo_points > 0.5 {
            format!("COMBO  +{}", combo.combo_points.round() as i32)
        } else {
            "COMBO".to_owned()
        };
        painter.text(
            Pos2::new(card.center().x, card.max.y - 11.0 * scale),
            Align2::CENTER_CENTER,
            badge,
            semibold((12.0 * scale).clamp(12.0, 24.0)),
            Color32::from_rgb(255, 214, 96),
        );
    }
}

fn draw_health_bar(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot) {
    if hud.hp_max <= 0 {
        return;
    }
    let ratio = (hud.hp as f32 / hud.hp_max as f32).clamp(0.0, 1.0);
    let pad = 22.0;
    // Scale bar width with `hp_max` (just like Rayman 3's extending lifebar:
    // base 40 HP -> 196px, extending +18px per +10 max HP cage upgrade).
    let ext_steps = ((hud.hp_max.max(40) - 40) as f32 / 10.0).clamp(0.0, 10.0);
    let card_w = (196.0 + ext_steps * 18.0).min(screen.width() * 0.36);
    let card = Rect::from_min_size(Pos2::new(screen.min.x + pad, screen.min.y + pad), Vec2::new(card_w, 44.0));
    let bg = if hud.hp_extending {
        Color32::from_rgba_unmultiplied(24, 34, 42, 220)
    } else {
        Color32::from_rgba_unmultiplied(18, 14, 34, 195)
    };
    let border_col = if hud.hp_extending {
        Color32::from_rgba_unmultiplied(255, 224, 108, 235)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 28)
    };
    painter.rect_filled(card, CornerRadius::same(12), bg);
    painter.rect_stroke(
        card,
        CornerRadius::same(12),
        Stroke::new(if hud.hp_extending { 2.0 } else { 1.0 }, border_col),
        egui::StrokeKind::Inside,
    );

    let (title, title_col) = if hud.hp_extending {
        ("LIFE EXTENDED!", Color32::from_rgb(255, 226, 112))
    } else {
        ("HEALTH", LILAC)
    };
    painter.text(
        Pos2::new(card.min.x + 12.0, card.min.y + 11.0),
        Align2::LEFT_CENTER,
        title,
        semibold(11.0),
        title_col,
    );
    painter.text(
        Pos2::new(card.max.x - 12.0, card.min.y + 11.0),
        Align2::RIGHT_CENTER,
        format!("{}/{}", hud.hp.max(0), hud.hp_max),
        semibold(12.0),
        if hud.hp_extending { Color32::from_rgb(165, 255, 196) } else { MIST },
    );

    let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + 12.0, card.min.y + 24.0), Pos2::new(card.max.x - 12.0, card.max.y - 9.0));
    painter.rect_filled(bar_bg, CornerRadius::same(5), Color32::from_rgba_unmultiplied(255, 255, 255, 24));
    if ratio > 0.0 {
        let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * ratio, bar_bg.max.y));
        let col = if hud.hp_extending {
            Color32::from_rgb(122, 248, 168)
        } else if ratio > 0.55 {
            Color32::from_rgb(76, 214, 142)
        } else if ratio > 0.25 {
            Color32::from_rgb(245, 189, 66)
        } else {
            BERRY
        };
        painter.rect_filled(fill, CornerRadius::same(5), col);
    }
}

fn draw_powerup_bar(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot) {
    let Some(kind) = hud.powerup_kind else { return };
    if hud.powerup_fill <= 0.001 {
        return;
    }
    let (label, accent) = match kind {
        0 => ("HEAVY METAL FIST", Color32::from_rgb(236, 78, 82)),
        1 => ("THROTTLE COPTER", Color32::from_rgb(252, 174, 48)),
        2 => ("LOCKJAW", Color32::from_rgb(76, 172, 255)),
        3 => ("SHOCK ROCKET", Color32::from_rgb(255, 118, 44)),
        4 => ("VORTEX", Color32::from_rgb(76, 224, 132)),
        _ => ("POWERUP", ACCENT),
    };
    let ratio = hud.powerup_fill.clamp(0.0, 1.0);
    let pad = 22.0;
    let y = if hud.hp_max > 0 { screen.min.y + pad + 52.0 } else { screen.min.y + pad };
    let card = Rect::from_min_size(Pos2::new(screen.min.x + pad, y), Vec2::new(236.0, 44.0));
    painter.rect_filled(card, CornerRadius::same(12), Color32::from_rgba_unmultiplied(18, 14, 34, 200));
    let border = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), if ratio < 0.25 { 225 } else { 135 });
    painter.rect_stroke(card, CornerRadius::same(12), Stroke::new(1.25, border), egui::StrokeKind::Inside);

    painter.text(
        Pos2::new(card.min.x + 12.0, card.min.y + 11.0),
        Align2::LEFT_CENTER,
        label,
        semibold(10.5),
        accent,
    );
    painter.text(
        Pos2::new(card.max.x - 12.0, card.min.y + 11.0),
        Align2::RIGHT_CENTER,
        format!("{:.1}s", hud.powerup_remaining_secs.max(0.0)),
        semibold(12.0),
        if ratio < 0.25 { Color32::from_rgb(255, 136, 112) } else { MIST },
    );

    let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + 12.0, card.min.y + 24.0), Pos2::new(card.max.x - 12.0, card.max.y - 9.0));
    painter.rect_filled(bar_bg, CornerRadius::same(5), Color32::from_rgba_unmultiplied(255, 255, 255, 24));
    let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * ratio, bar_bg.max.y));
    painter.rect_filled(fill, CornerRadius::same(5), accent);
}

fn draw_target_bar(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot) {
    let Some(name) = &hud.target_name else { return };
    if hud.target_hp_max <= 0 {
        return;
    }
    let ratio = (hud.target_hp as f32 / hud.target_hp_max as f32).clamp(0.0, 1.0);
    let w = 220.0;
    let card = Rect::from_min_size(Pos2::new(screen.center().x - w * 0.5, screen.min.y + 22.0), Vec2::new(w, 40.0));
    painter.rect_filled(card, CornerRadius::same(10), Color32::from_rgba_unmultiplied(24, 12, 26, 195));
    painter.rect_stroke(card, CornerRadius::same(10), Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 95, 110, 80)), egui::StrokeKind::Inside);

    let clean_name = name.trim_start_matches("BEN_").trim_start_matches("Mic_").replace('_', " ");
    painter.text(
        Pos2::new(card.center().x, card.min.y + 11.0),
        Align2::CENTER_CENTER,
        clean_name,
        semibold(12.0),
        MIST,
    );
    let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + 12.0, card.min.y + 23.0), Pos2::new(card.max.x - 12.0, card.max.y - 8.0));
    painter.rect_filled(bar_bg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(255, 255, 255, 24));
    if ratio > 0.0 {
        let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * ratio, bar_bg.max.y));
        painter.rect_filled(fill, CornerRadius::same(4), BERRY);
    }
}

fn draw_score_popups(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot, view_proj: Mat4) {
    for popup in &hud.score_popups {
        let clip = view_proj * popup.position.extend(1.0);
        if clip.w <= 0.05 {
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.05 || ndc.y.abs() > 1.05 || ndc.z <= 0.0 || ndc.z >= 1.0 {
            continue;
        }
        let sx = screen.min.x + (ndc.x * 0.5 + 0.5) * screen.width();
        let sy = screen.min.y + (0.5 - ndc.y * 0.5) * screen.height();

        let t = (popup.age / popup.lifetime.max(0.01)).clamp(0.0, 1.0);
        // Smooth fade-in over first 8% and fade-out over final 35% of life.
        let alpha = ((t / 0.08).min(1.0) * ((1.0 - t) / 0.35).min(1.0)).clamp(0.0, 1.0);
        let a = (alpha * 255.0).round() as u8;
        if a < 4 {
            continue;
        }
        // Bold elastic pop-in scale so floating gem scores are immediately legible.
        let pop = if t < 0.14 { 0.88 + (t / 0.14) * 0.28 } else { 1.16 - ((t - 0.14) / 0.22).min(1.0) * 0.14 };
        let base_px = if popup.points >= 100 { 46.0 } else if popup.points >= 30 { 40.0 } else { 34.0 };
        let font = display((base_px * pop).clamp(28.0, 56.0));
        let label = if popup.points > 0 { format!("+{}", popup.points) } else { format!("{}", popup.points) };

        let fg = if popup.points >= 100 {
            Color32::from_rgba_unmultiplied(255, 168, 72, a)
        } else if popup.points >= 30 {
            Color32::from_rgba_unmultiplied(255, 224, 92, a)
        } else {
            Color32::from_rgba_unmultiplied(255, 242, 136, a)
        };
        let outline = Color32::from_rgba_unmultiplied(16, 8, 26, ((alpha * 0.95) * 255.0) as u8);
        let pos = Pos2::new(sx, sy);
        for (dx, dy) in [
            (-2.5, 0.0),
            (2.5, 0.0),
            (0.0, -2.5),
            (0.0, 2.5),
            (-1.8, -1.8),
            (1.8, -1.8),
            (-1.8, 1.8),
            (1.8, 1.8),
            (2.5, 3.5),
        ] {
            painter.text(Pos2::new(pos.x + dx, pos.y + dy), Align2::CENTER_CENTER, &label, font.clone(), outline);
        }
        painter.text(pos, Align2::CENTER_CENTER, &label, font, fg);
    }
}

fn draw_score_and_cages(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot) {
    let pad = 22.0;
    let w = 196.0;
    let show_combo = hud.combo_active || hud.combo_points > 0;
    let h = if show_combo { 84.0 } else { 48.0 };
    let card = Rect::from_min_size(Pos2::new(screen.max.x - pad - w, screen.min.y + pad), Vec2::new(w, h));
    painter.rect_filled(card, CornerRadius::same(12), Color32::from_rgba_unmultiplied(18, 14, 34, 198));
    let border = if show_combo {
        Color32::from_rgba_unmultiplied(255, 206, 72, 210)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 28)
    };
    painter.rect_stroke(card, CornerRadius::same(12), Stroke::new(if show_combo { 1.5 } else { 1.0 }, border), egui::StrokeKind::Inside);

    painter.text(
        Pos2::new(card.min.x + 12.0, card.min.y + 14.0),
        Align2::LEFT_CENTER,
        "SCORE",
        semibold(11.0),
        LILAC,
    );
    painter.text(
        Pos2::new(card.max.x - 12.0, card.min.y + 14.0),
        Align2::RIGHT_CENTER,
        format!("{}", hud.score_total),
        semibold(16.0),
        ACCENT,
    );

    painter.text(
        Pos2::new(card.min.x + 12.0, card.min.y + 34.0),
        Align2::LEFT_CENTER,
        "CAGES",
        semibold(11.0),
        LILAC,
    );
    painter.text(
        Pos2::new(card.max.x - 12.0, card.min.y + 34.0),
        Align2::RIGHT_CENTER,
        format!("{}", hud.cages_total),
        semibold(14.0),
        MIST,
    );

    if show_combo {
        let gold = Color32::from_rgb(255, 214, 84);
        painter.text(
            Pos2::new(card.min.x + 12.0, card.min.y + 55.0),
            Align2::LEFT_CENTER,
            "COMBO",
            semibold(11.5),
            gold,
        );
        let right_text = if hud.combo_points > 0 {
            format!("+{}", hud.combo_points)
        } else {
            "CHAIN!".to_owned()
        };
        painter.text(
            Pos2::new(card.max.x - 12.0, card.min.y + 55.0),
            Align2::RIGHT_CENTER,
            right_text,
            semibold(14.0),
            Color32::from_rgb(255, 238, 132),
        );

        let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + 12.0, card.min.y + 67.0), Pos2::new(card.max.x - 12.0, card.max.y - 8.0));
        painter.rect_filled(bar_bg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(255, 255, 255, 28));
        let fill_ratio = hud.combo_fill.clamp(0.0, 1.0);
        if fill_ratio > 0.0 {
            let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * fill_ratio, bar_bg.max.y));
            let col = if fill_ratio > 0.30 {
                Color32::from_rgb(255, 196, 56)
            } else {
                Color32::from_rgb(255, 108, 64)
            };
            painter.rect_filled(fill, CornerRadius::same(4), col);
        }
    }
}

/// Crisp, widescreen-aligned first-person telephoto zoom meter (1.0x .. 10.0x).
fn draw_fp_zoom_meter(painter: &egui::Painter, screen: Rect, zoom: f32) {
    let frac = ((zoom - 1.0) / 9.0).clamp(0.0, 1.0);
    let w = 290.0;
    let h = 44.0;
    let cx = screen.center().x;
    let y0 = screen.min.y + 22.0;
    let card = Rect::from_min_size(Pos2::new(cx - w * 0.5, y0), Vec2::new(w, h));

    painter.rect_filled(card, CornerRadius::same(12), Color32::from_rgba_unmultiplied(16, 14, 34, 205));
    painter.rect_stroke(
        card,
        CornerRadius::same(12),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 175, 255, 115)),
        egui::StrokeKind::Inside,
    );

    let bar_y = card.min.y + 28.0;
    let bar_x0 = card.min.x + 30.0;
    let bar_x1 = card.max.x - 30.0;
    let bar_rect = Rect::from_min_max(Pos2::new(bar_x0, bar_y - 4.0), Pos2::new(bar_x1, bar_y + 4.0));

    // Top row: label on left, live zoom readout on right.
    painter.text(
        Pos2::new(bar_x0, card.min.y + 12.0),
        Align2::LEFT_CENTER,
        "ZOOM",
        semibold(10.5),
        LILAC,
    );
    painter.text(
        Pos2::new(bar_x1, card.min.y + 12.0),
        Align2::RIGHT_CENTER,
        format!("x{:.1}", zoom.clamp(1.0, 10.0)),
        semibold(13.0),
        Color32::from_rgb(142, 224, 255),
    );

    // Track, tick marks, active fill, and thumb indicator.
    painter.text(Pos2::new(card.min.x + 15.0, bar_y), Align2::CENTER_CENTER, "-", semibold(17.0), MIST);
    painter.text(Pos2::new(card.max.x - 15.0, bar_y), Align2::CENTER_CENTER, "+", semibold(16.0), MIST);
    painter.rect_filled(bar_rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(255, 255, 255, 34));

    // Subtle ticks at 2x..9x.
    for step in 1..9 {
        let tx = bar_x0 + (bar_x1 - bar_x0) * (step as f32 / 9.0);
        painter.line_segment(
            [Pos2::new(tx, bar_y - 3.0), Pos2::new(tx, bar_y + 3.0)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 42)),
        );
    }

    let thumb_x = bar_x0 + (bar_x1 - bar_x0) * frac;
    if frac > 0.002 {
        let fill = Rect::from_min_max(bar_rect.min, Pos2::new(thumb_x, bar_rect.max.y));
        painter.rect_filled(fill, CornerRadius::same(4), Color32::from_rgb(76, 178, 255));
    }
    painter.circle_filled(Pos2::new(thumb_x, bar_y), 6.0, Color32::from_rgb(225, 246, 255));
    painter.circle_stroke(Pos2::new(thumb_x, bar_y), 6.0, Stroke::new(1.5, Color32::from_rgb(42, 132, 232)));
}

/// Minigame timer/progress bar driven by `ZHT_BonusInterface`'s `LaunchAGO(5606)`.
fn draw_bonus_gauge(painter: &egui::Painter, screen: Rect, hud: &HudSnapshot) {
    let Some(fill_ratio) = hud.bonus_gauge else { return };
    let ratio = fill_ratio.clamp(0.0, 1.0);
    let w = 240.0;
    let h = 34.0;
    let card = Rect::from_min_size(Pos2::new(screen.center().x - w * 0.5, screen.min.y + 22.0), Vec2::new(w, h));
    painter.rect_filled(card, CornerRadius::same(10), Color32::from_rgba_unmultiplied(18, 14, 34, 198));
    let accent = if ratio > 0.30 {
        Color32::from_rgb(255, 196, 56)
    } else {
        BERRY
    };
    painter.rect_stroke(
        card,
        CornerRadius::same(10),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 140)),
        egui::StrokeKind::Inside,
    );
    let bar_bg = Rect::from_min_max(Pos2::new(card.min.x + 12.0, card.min.y + 12.0), Pos2::new(card.max.x - 12.0, card.max.y - 12.0));
    painter.rect_filled(bar_bg, CornerRadius::same(5), Color32::from_rgba_unmultiplied(255, 255, 255, 28));
    if ratio > 0.002 {
        let fill = Rect::from_min_max(bar_bg.min, Pos2::new(bar_bg.min.x + bar_bg.width() * ratio, bar_bg.max.y));
        painter.rect_filled(fill, CornerRadius::same(5), accent);
    }
}

/// High-contrast 3D-projected aiming reticle for Upper Spire (`Tower_30`)'s
/// Armaguiddon rear turret (`Mic_mRazorFly.rule[2]`).
///
/// Tracks the gun barrel's exact world firing ray, blooms subtly with cannon
/// recoil, and highlights when an enemy shuttle enters the shot hit radius.
fn draw_turret_reticle(
    painter: &egui::Painter,
    screen: Rect,
    reticle: r3_sim::TurretReticle,
    view_proj: Mat4,
) {
    let clip = view_proj * reticle.aim_point.extend(1.0);
    if clip.w <= 0.05 {
        return;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z <= 0.0 || ndc.z >= 1.0 {
        return;
    }
    let sx = screen.min.x + (ndc.x * 0.5 + 0.5) * screen.width();
    let sy = screen.min.y + (0.5 - ndc.y * 0.5) * screen.height();
    let bounds = screen.shrink(28.0);
    let center = Pos2::new(sx.clamp(bounds.min.x, bounds.max.x), sy.clamp(bounds.min.y, bounds.max.y));

    let locked = reticle.target_locked;
    let recoil_px = reticle.recoil.clamp(0.0, 1.0) * 7.5;
    let outer_r = (if locked { 19.0 } else { 22.0 }) + recoil_px;
    let inner_gap = (if locked { 6.5 } else { 8.0 }) + recoil_px * 0.45;
    let tick_len = 8.5;

    let main_col = if locked {
        Color32::from_rgb(255, 96, 72)
    } else {
        Color32::from_rgb(255, 214, 92)
    };
    let glow_col = if locked {
        Color32::from_rgba_unmultiplied(255, 96, 72, 64)
    } else {
        Color32::from_rgba_unmultiplied(255, 214, 92, 46)
    };
    let shadow = Color32::from_rgba_unmultiplied(10, 6, 20, 210);
    let core_col = Color32::from_rgb(255, 252, 240);

    // Soft translucent halo for instant eye tracking across bright sky & explosions.
    painter.circle_stroke(center, outer_r, Stroke::new(5.0, glow_col));

    // Crisp outer target ring with dark outline for visibility over any background.
    painter.circle_stroke(center, outer_r, Stroke::new(3.6, shadow));
    painter.circle_stroke(center, outer_r, Stroke::new(1.8, main_col));

    // Four cardinal hairline ticks pointing inward toward the center pip.
    let dirs = [Vec2::new(1.0, 0.0), Vec2::new(-1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(0.0, -1.0)];
    for d in dirs {
        let p0 = center + d * inner_gap;
        let p1 = center + d * (inner_gap + tick_len);
        painter.line_segment([p0, p1], Stroke::new(3.8, shadow));
        painter.line_segment([p0, p1], Stroke::new(2.0, main_col));
    }

    // Four angled corner brackets around the outer perimeter (tighten on lock-on).
    let br_r = outer_r + 5.5;
    let br_arm = 6.5;
    for (sx_sign, sy_sign) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let corner = center + Vec2::new(sx_sign * br_r * 0.72, sy_sign * br_r * 0.72);
        let h_end = corner + Vec2::new(-sx_sign * br_arm, 0.0);
        let v_end = corner + Vec2::new(0.0, -sy_sign * br_arm);
        for seg in [[corner, h_end], [corner, v_end]] {
            painter.line_segment(seg, Stroke::new(3.8, shadow));
            painter.line_segment(seg, Stroke::new(2.0, if locked { core_col } else { main_col }));
        }
    }

    // Center precision pip (matches the exact shot line).
    painter.circle_filled(center, 3.6, shadow);
    painter.circle_filled(center, 2.2, if locked { main_col } else { core_col });
}
