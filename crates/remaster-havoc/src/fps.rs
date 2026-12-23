//! Ultra-lightweight framerate counter HUD.
//!
//! Designed for near-zero runtime overhead:
//! - Fixed stack ring buffer (`64` samples, zero heap allocations per frame).
//! - O(1) running sum with periodic exact drift correction.
//! - 4 Hz throttled text formatting and cached `egui::Galley` reuse so font
//!   shaping runs at most 4 times per second instead of every frame.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, CornerRadius, Galley, Id, LayerId, Order, Pos2, Rect, Stroke, StrokeKind, Vec2};

use crate::settings::DlssMode;
use crate::ui::theme::semibold;

const WINDOW: usize = 64;
const REFRESH_INTERVAL: Duration = Duration::from_millis(250);

/// Minimal-overhead rolling FPS & frametime tracker with cached glyph layout.
pub struct FpsCounter {
    samples: [f32; WINDOW],
    cursor: usize,
    count: usize,
    sum_s: f32,
    last_frame: Option<Instant>,
    last_refresh: Option<Instant>,
    cached_fps: f32,
    cached_ms: f32,
    cached_tag: &'static str,
    text_buf: String,
    cached_galley: Option<Arc<Galley>>,
    cached_pixels_per_point: f32,
    cached_color: Color32,
}

impl Default for FpsCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl FpsCounter {
    pub fn new() -> Self {
        Self {
            samples: [0.0; WINDOW],
            cursor: 0,
            count: 0,
            sum_s: 0.0,
            last_frame: None,
            last_refresh: None,
            cached_fps: 0.0,
            cached_ms: 0.0,
            cached_tag: "",
            text_buf: String::with_capacity(32),
            cached_galley: None,
            cached_pixels_per_point: 0.0,
            cached_color: Color32::from_rgb(132, 240, 174),
        }
    }

    /// Records the arrival of a new frame. Zero allocations, O(1) work.
    #[inline]
    pub fn tick(&mut self, now: Instant) {
        if let Some(prev) = self.last_frame {
            let dt = now.saturating_duration_since(prev).as_secs_f32().clamp(0.0001, 0.5);
            self.push_dt(dt);
        }
        self.last_frame = Some(now);
    }

    /// Pushes a raw frame delta in seconds (exposed for deterministic unit tests).
    #[inline]
    pub fn push_dt(&mut self, dt_s: f32) {
        let dt = dt_s.clamp(0.0001, 0.5);
        if self.count < WINDOW {
            self.samples[self.cursor] = dt;
            self.sum_s += dt;
            self.count += 1;
        } else {
            let old = self.samples[self.cursor];
            self.samples[self.cursor] = dt;
            self.sum_s += dt - old;
        }
        self.cursor = (self.cursor + 1) % WINDOW;
        // Exact resync once per full ring wrap prevents any floating-point drift.
        if self.cursor == 0 && self.count == WINDOW {
            self.sum_s = self.samples.iter().copied().sum();
        }
    }

    /// Current smoothed frames per second and frame time in milliseconds.
    #[inline]
    pub fn metrics(&self) -> (f32, f32) {
        if self.count == 0 || self.sum_s <= 1e-6 {
            return (0.0, 0.0);
        }
        let avg_s = self.sum_s / self.count as f32;
        (1.0 / avg_s, avg_s * 1000.0)
    }

    /// Draws the compact FPS pill on the foreground layer without allocating
    /// per-frame strings or re-shaping glyphs between 4 Hz refreshes.
    pub fn draw(&mut self, ctx: &egui::Context, now: Instant, active_dlss: Option<DlssMode>) {
        let tag = match active_dlss {
            Some(DlssMode::Dlaa) => " · DLAA",
            Some(DlssMode::Quality) => " · DLSS Q",
            Some(DlssMode::Balanced) => " · DLSS B",
            Some(DlssMode::Performance) => " · DLSS P",
            Some(DlssMode::UltraPerformance) => " · DLSS UP",
            Some(DlssMode::Off) | None => "",
        };

        let ppp = ctx.pixels_per_point();
        let due = self.last_refresh.is_none_or(|t| now.saturating_duration_since(t) >= REFRESH_INTERVAL)
            || self.cached_tag != tag
            || self.cached_galley.is_none()
            || (self.cached_pixels_per_point - ppp).abs() > 0.001;

        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::unique("fps_hud")));

        if due {
            let (fps, ms) = self.metrics();
            self.cached_fps = fps;
            self.cached_ms = ms;
            self.cached_tag = tag;
            self.last_refresh = Some(now);
            self.cached_pixels_per_point = ppp;

            self.text_buf.clear();
            if fps > 0.5 {
                let _ = write!(self.text_buf, "{:3.0} FPS  {:.1} ms{}", fps, ms, tag);
            } else {
                let _ = write!(self.text_buf, "-- FPS{}", tag);
            }

            let color = if fps <= 0.5 || fps >= 55.0 {
                Color32::from_rgb(138, 242, 178)
            } else if fps >= 30.0 {
                Color32::from_rgb(250, 212, 118)
            } else {
                Color32::from_rgb(252, 126, 120)
            };
            self.cached_color = color;
            self.cached_galley = Some(painter.layout_no_wrap(
                self.text_buf.clone(),
                semibold(13.5),
                color,
            ));
        }

        let Some(galley) = self.cached_galley.as_ref() else { return };
        let screen = ctx.content_rect();
        let pad = Vec2::new(9.0, 4.5);
        let box_size = galley.size() + pad * 2.0;
        let anchor = Align2::RIGHT_TOP.pos_in_rect(&screen.shrink(12.0));
        let rect = Rect::from_min_size(Pos2::new(anchor.x - box_size.x, anchor.y), box_size);

        painter.rect_filled(rect, CornerRadius::same(7), Color32::from_rgba_unmultiplied(10, 12, 20, 172));
        painter.rect_stroke(
            rect,
            CornerRadius::same(7),
            Stroke::new(1.0, self.cached_color.gamma_multiply(0.32)),
            StrokeKind::Inside,
        );
        painter.galley(rect.min + pad, Arc::clone(galley), self.cached_color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_computes_exact_average_without_drift() {
        let mut c = FpsCounter::new();
        assert_eq!(c.metrics(), (0.0, 0.0));
        for _ in 0..200 {
            c.push_dt(1.0 / 120.0);
        }
        let (fps, ms) = c.metrics();
        assert!((fps - 120.0).abs() < 0.05, "expected ~120 fps, got {fps}");
        assert!((ms - (1000.0 / 120.0)).abs() < 0.02, "expected ~8.33 ms, got {ms}");

        // Transition smoothly to 60 FPS after a full window of 60 FPS frames.
        for _ in 0..WINDOW {
            c.push_dt(1.0 / 60.0);
        }
        let (fps2, ms2) = c.metrics();
        assert!((fps2 - 60.0).abs() < 0.05, "expected ~60 fps, got {fps2}");
        assert!((ms2 - (1000.0 / 60.0)).abs() < 0.02, "expected ~16.67 ms, got {ms2}");
    }
}
