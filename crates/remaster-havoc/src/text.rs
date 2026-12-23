//! Text textures: textures whose content is text (titles such as "Stage
//! clear") are generated from a font instead of loaded as images, so a new
//! font or new words change them; nothing has to be redrawn by hand.
//!
//! Each one is described by an entry: the words, the font role, colours,
//! outline and shadow. Entries come from the built-in list
//! (`assets/text/titles.toml`) and from `text.toml` in the rework folder,
//! whose entries replace built-in ones with the same `path`.
//!
//! The text is laid out in the area of the original that holds its text (by
//! default, the part that isn't transparent), so it lands where the game's
//! surfaces expect it, and rendered at up to 4x the original resolution.

use std::collections::HashMap;
use std::path::Path;

use ab_glyph::{Font, FontArc, Glyph, PxScale, ScaleFont, point};
use r3_data::gf::Image;
use serde::Deserialize;

use crate::fonts::{FontSet, Role};

const BUILTIN: &str = include_str!("../assets/text/titles.toml");
const MAX_SCALE: u32 = 4;
const MAX_SIDE: u32 = 2048;

/// Starting content for the rework folder's `text.toml`.
pub const USER_FILE_TEMPLATE: &str = r##"# Text textures: textures that are generated from a font instead of loaded as
# images. Entries here replace the built-in ones with the same `path`.
# Changes show up as soon as this file is saved.
#
# [[texture]]
# path = "bonus/stageclear_ps2.gf"       # the texture's path in its archive
# text = "STAGE CLEAR"                   # \n starts a new line
# font = "titles"                        # titles, game_text, small_text, menu_title, ...
# color = ["#ffd21a", "#f0b400"]         # one colour, or top and bottom of a gradient
# outline = { color = "#1a0c0a", width = 2 }
# shadow = { color = "#00000080", offset = [2, 2] }
#
# Optional:
# area = [17, 12, 222, 40]   # x, y, width, height in pixels of the original
#                            # (default: the part of the original that isn't transparent)
# size = 14                  # text size in pixels of the original; the text wraps to
#                            # the area (default: sized to fill the area)
# over_original = true       # draw onto the original picture instead of a clear image
# background = "#000000"     # fill the area first (covers the original's text)
# align = "left"             # left, center (default) or right
#
# To keep a texture as its original image:
# [[texture]]
# path = "bonus/en_ship_map_ps2.gf"
# enabled = false
"##;

#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Align {
    Left,
    #[default]
    Center,
    Right,
}

/// Straight-alpha colour, 0..1.
pub type Rgba = [f32; 4];

#[derive(Debug, Clone, PartialEq)]
pub struct TextTexture {
    pub path: String,
    pub text: String,
    pub font: Role,
    /// Top and bottom of the fill (the same colour twice for a solid fill).
    pub color: [Rgba; 2],
    pub outline: Option<(Rgba, f32)>,
    pub shadow: Option<(Rgba, [f32; 2])>,
    pub area: Option<[u32; 4]>,
    pub size: Option<f32>,
    pub over_original: bool,
    pub background: Option<Rgba>,
    pub align: Align,
}

/// All text texture entries in effect.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextDefs {
    /// By lower-case texture path; `None` = switched off (`enabled = false`).
    defs: HashMap<String, Option<TextTexture>>,
    /// Problems with the user's file (its other entries still apply).
    pub errors: Vec<String>,
}

impl TextDefs {
    /// The built-in entries, then those of `user_file` if it exists.
    pub fn load(user_file: &Path) -> Self {
        let mut defs = Self::default();
        if let Err(e) = defs.add(BUILTIN) {
            defs.errors.push(format!("built-in text textures: {e}"));
        }
        if let Ok(text) = std::fs::read_to_string(user_file) {
            if let Err(e) = defs.add(&text) {
                defs.errors.push(format!("{}: {e}", user_file.display()));
            }
        }
        defs
    }

    fn add(&mut self, toml_text: &str) -> Result<(), String> {
        let file: RawFile = toml::from_str(toml_text).map_err(|e| e.to_string())?;
        let mut problems = Vec::new();
        for raw in file.texture {
            let key = raw.path.to_lowercase();
            let path = raw.path.clone();
            if !raw.enabled {
                self.defs.insert(key, None);
                continue;
            }
            match raw.parse() {
                Ok(def) => {
                    self.defs.insert(key, Some(def));
                }
                Err(e) => problems.push(format!("{path}: {e}")),
            }
        }
        if problems.is_empty() { Ok(()) } else { Err(problems.join("; ")) }
    }

    /// The entry for a texture, if it is generated from text.
    pub fn get(&self, path: &str) -> Option<&TextTexture> {
        self.defs.get(&path.to_lowercase()).and_then(Option::as_ref)
    }

    /// Paths of all textures generated from text.
    pub fn paths(&self) -> Vec<String> {
        let mut paths: Vec<String> = self.defs.values().flatten().map(|d| d.path.clone()).collect();
        paths.sort();
        paths
    }

    /// Whether `path` is mentioned at all (also when switched off).
    pub fn mentions(&self, path: &str) -> bool {
        self.defs.contains_key(&path.to_lowercase())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFile {
    #[serde(default)]
    texture: Vec<RawDef>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDef {
    path: String,
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(default)]
    text: String,
    #[serde(default = "titles")]
    font: String,
    #[serde(default)]
    color: Option<Fill>,
    outline: Option<RawOutline>,
    shadow: Option<RawShadow>,
    area: Option<[u32; 4]>,
    size: Option<f32>,
    #[serde(default)]
    over_original: bool,
    background: Option<String>,
    #[serde(default)]
    align: Align,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Fill {
    One(String),
    Two([String; 2]),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOutline {
    color: String,
    width: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawShadow {
    color: String,
    offset: [f32; 2],
}

fn yes() -> bool {
    true
}

fn titles() -> String {
    "titles".into()
}

impl RawDef {
    fn parse(self) -> Result<TextTexture, String> {
        let font = Role::from_key(&self.font).ok_or_else(|| format!("unknown font \"{}\"", self.font))?;
        let color = match &self.color {
            None => [[1.0; 4]; 2],
            Some(Fill::One(c)) => [colour(c)?; 2],
            Some(Fill::Two([a, b])) => [colour(a)?, colour(b)?],
        };
        let outline = self.outline.map(|o| colour(&o.color).map(|c| (c, o.width.max(0.0)))).transpose()?;
        let shadow = self.shadow.map(|s| colour(&s.color).map(|c| (c, s.offset))).transpose()?;
        let background = self.background.as_deref().map(colour).transpose()?;
        if self.text.trim().is_empty() {
            return Err("no text".into());
        }
        Ok(TextTexture {
            path: self.path,
            text: self.text,
            font,
            color,
            outline,
            shadow,
            area: self.area,
            size: self.size.filter(|s| *s > 0.0),
            over_original: self.over_original,
            background,
            align: self.align,
        })
    }
}

/// `#rrggbb` or `#rrggbbaa`.
fn colour(s: &str) -> Result<Rgba, String> {
    let hex = s.trim().strip_prefix('#').unwrap_or(s.trim());
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map(|v| v as f32 / 255.0);
    match hex.len() {
        6 | 8 if hex.is_ascii() => {
            let a = if hex.len() == 8 { byte(6) } else { Ok(1.0) };
            match (byte(0), byte(2), byte(4), a) {
                (Ok(r), Ok(g), Ok(b), Ok(a)) => Ok([r, g, b, a]),
                _ => Err(format!("bad colour \"{s}\"")),
            }
        }
        _ => Err(format!("bad colour \"{s}\" (use #rrggbb or #rrggbbaa)")),
    }
}

/// Generates the texture described by `def`, using the original texture for
/// its size and layout (and as the picture underneath, with `over_original`).
pub fn render(def: &TextTexture, fonts: &FontSet, original: &Image) -> Image {
    let scale = MAX_SCALE.min(MAX_SIDE / original.width.max(original.height).max(1)).max(1);
    let (w, h) = (original.width * scale, original.height * scale);
    let s = scale as f32;
    let mut canvas = Canvas { w, h, px: vec![[0.0; 4]; (w * h) as usize] };
    if def.over_original {
        canvas.draw_upscaled(original, scale);
    }
    let area = def
        .area
        .or_else(|| visible_bounds(original))
        .unwrap_or([0, 0, original.width, original.height])
        .map(|v| v as f32 * s);
    let area = Rect { x0: area[0], y0: area[1], x1: area[0] + area[2], y1: area[1] + area[3] };
    if let Some(bg) = def.background {
        canvas.fill_rect(area, bg);
    }

    let font = &fonts.get(def.font).font;
    let outline_w = def.outline.map_or(0.0, |(_, w)| w * s);
    let shadow_off = def.shadow.map_or([0.0, 0.0], |(_, o)| [o[0] * s, o[1] * s]);
    let pad = outline_w + 1.0;
    let inner = Rect {
        x0: area.x0 + pad + (-shadow_off[0]).max(0.0),
        y0: area.y0 + pad + (-shadow_off[1]).max(0.0),
        x1: area.x1 - pad - shadow_off[0].max(0.0),
        y1: area.y1 - pad - shadow_off[1].max(0.0),
    };
    if inner.width() <= 1.0 || inner.height() <= 1.0 {
        return canvas.into_image();
    }

    // lay out: a given size wraps to the area; otherwise the text fills it
    let (glyphs, ink) = match def.size {
        Some(size) => {
            let px = size * s;
            let lines = wrap(font, px, &def.text, inner.width());
            layout(font, px, &lines, def.align)
        }
        None => {
            let lines: Vec<String> = def.text.lines().map(str::to_owned).collect();
            let (_, probe) = layout(font, 100.0, &lines, def.align);
            let fit = (inner.width() / probe.width().max(1.0)).min(inner.height() / probe.height().max(1.0));
            layout(font, 100.0 * fit, &lines, def.align)
        }
    };
    let dx = match def.align {
        Align::Left => inner.x0 - ink.x0,
        Align::Center => (inner.x0 + inner.x1 - ink.x0 - ink.x1) / 2.0,
        Align::Right => inner.x1 - ink.x1,
    };
    let dy = (inner.y0 + inner.y1 - ink.y0 - ink.y1) / 2.0;
    let ink = Rect { x0: ink.x0 + dx, y0: ink.y0 + dy, x1: ink.x1 + dx, y1: ink.y1 + dy };

    let mut fill = vec![0.0f32; (w * h) as usize];
    for g in glyphs {
        let mut g = g;
        g.position = point(g.position.x + dx, g.position.y + dy);
        if let Some(outlined) = font.outline_glyph(g) {
            let b = outlined.px_bounds();
            outlined.draw(|x, y, c| {
                let (px, py) = (b.min.x as i64 + x as i64, b.min.y as i64 + y as i64);
                if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                    let m = &mut fill[(py as u32 * w + px as u32) as usize];
                    *m = (*m + c).min(1.0);
                }
            });
        }
    }
    let around = outline_w.ceil() + 2.0;
    let region = Rect { x0: ink.x0 - around, y0: ink.y0 - around, x1: ink.x1 + around, y1: ink.y1 + around };
    let body = match def.outline {
        Some(_) => grow(&fill, w, h, region, outline_w),
        None => fill.clone(),
    };
    if let Some((color, _)) = def.shadow {
        let (ox, oy) = (shadow_off[0].round() as i64, shadow_off[1].round() as i64);
        canvas.blend(|x, y| {
            let (sx, sy) = (x as i64 - ox, y as i64 - oy);
            let a = if sx >= 0 && sy >= 0 && (sx as u32) < w && (sy as u32) < h { body[(sy as u32 * w + sx as u32) as usize] } else { 0.0 };
            (color, a)
        });
    }
    if let Some((color, _)) = def.outline {
        canvas.blend(|x, y| (color, body[(y * w + x) as usize]));
    }
    let [top, bottom] = def.color;
    canvas.blend(|x, y| {
        let t = ((y as f32 + 0.5 - ink.y0) / ink.height().max(1.0)).clamp(0.0, 1.0);
        let c = [0, 1, 2, 3].map(|i| top[i] + (bottom[i] - top[i]) * t);
        (c, fill[(y * w + x) as usize])
    });
    canvas.into_image()
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl Rect {
    fn width(&self) -> f32 {
        self.x1 - self.x0
    }
    fn height(&self) -> f32 {
        self.y1 - self.y0
    }
}

/// Positions the glyphs of `lines` (first baseline at the ascent) and returns
/// them with the bounds of their ink.
fn layout(font: &FontArc, px: f32, lines: &[String], align: Align) -> (Vec<Glyph>, Rect) {
    let scaled = font.as_scaled(PxScale::from(px));
    let line_h = scaled.ascent() - scaled.descent() + scaled.line_gap();
    let widths: Vec<f32> = lines.iter().map(|l| line_width(font, px, l)).collect();
    let widest = widths.iter().copied().fold(0.0, f32::max);
    let mut glyphs = Vec::new();
    for (i, (line, lw)) in lines.iter().zip(&widths).enumerate() {
        let mut x = match align {
            Align::Left => 0.0,
            Align::Center => (widest - lw) / 2.0,
            Align::Right => widest - lw,
        };
        let y = scaled.ascent() + i as f32 * line_h;
        let mut prev = None;
        for c in line.chars() {
            let id = font.glyph_id(c);
            if let Some(p) = prev {
                x += scaled.kern(p, id);
            }
            glyphs.push(id.with_scale_and_position(px, point(x, y)));
            x += scaled.h_advance(id);
            prev = Some(id);
        }
    }
    let mut ink = Rect { x0: f32::MAX, y0: f32::MAX, x1: f32::MIN, y1: f32::MIN };
    for g in &glyphs {
        if let Some(o) = font.outline_glyph(g.clone()) {
            let b = o.px_bounds();
            ink = Rect { x0: ink.x0.min(b.min.x), y0: ink.y0.min(b.min.y), x1: ink.x1.max(b.max.x), y1: ink.y1.max(b.max.y) };
        }
    }
    if ink.x0 > ink.x1 {
        ink = Rect { x0: 0.0, y0: 0.0, x1: 0.0, y1: 0.0 };
    }
    (glyphs, ink)
}

fn line_width(font: &FontArc, px: f32, line: &str) -> f32 {
    let scaled = font.as_scaled(PxScale::from(px));
    let mut width = 0.0;
    let mut prev = None;
    for c in line.chars() {
        let id = font.glyph_id(c);
        if let Some(p) = prev {
            width += scaled.kern(p, id);
        }
        width += scaled.h_advance(id);
        prev = Some(id);
    }
    width
}

/// Breaks text into lines no wider than `max` (explicit line breaks kept).
fn wrap(font: &FontArc, px: f32, text: &str, max: f32) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.lines() {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if line.is_empty() { word.to_owned() } else { format!("{line} {word}") };
            if !line.is_empty() && line_width(font, px, &candidate) > max {
                lines.push(std::mem::replace(&mut line, word.to_owned()));
            } else {
                line = candidate;
            }
        }
        lines.push(line);
    }
    lines
}

/// The mask grown by `radius` pixels (anti-aliased), within `region`: an
/// exact Euclidean distance transform of the covered pixels.
fn grow(mask: &[f32], w: u32, h: u32, region: Rect, radius: f32) -> Vec<f32> {
    let x0 = region.x0.floor().max(0.0) as usize;
    let y0 = region.y0.floor().max(0.0) as usize;
    let x1 = (region.x1.ceil().max(0.0) as usize).min(w as usize);
    let y1 = (region.y1.ceil().max(0.0) as usize).min(h as usize);
    let mut out = mask.to_vec();
    if x1 <= x0 || y1 <= y0 {
        return out;
    }
    let (rw, rh) = (x1 - x0, y1 - y0);
    const FAR: f64 = 1e20;
    let mut dist: Vec<f64> = (0..rw * rh)
        .map(|i| if mask[(y0 + i / rw) * w as usize + x0 + i % rw] >= 0.5 { 0.0 } else { FAR })
        .collect();
    let n = rw.max(rh);
    let (mut f, mut d, mut v, mut z) = (vec![0.0; n], vec![0.0; n], vec![0usize; n], vec![0.0; n + 1]);
    for y in 0..rh {
        f[..rw].copy_from_slice(&dist[y * rw..(y + 1) * rw]);
        distance_1d(&f[..rw], &mut d[..rw], &mut v, &mut z);
        dist[y * rw..(y + 1) * rw].copy_from_slice(&d[..rw]);
    }
    for x in 0..rw {
        for y in 0..rh {
            f[y] = dist[y * rw + x];
        }
        distance_1d(&f[..rh], &mut d[..rh], &mut v, &mut z);
        for y in 0..rh {
            dist[y * rw + x] = d[y];
        }
    }
    for y in 0..rh {
        for x in 0..rw {
            let i = (y0 + y) * w as usize + x0 + x;
            let edge = (radius + 0.5 - dist[y * rw + x].sqrt() as f32).clamp(0.0, 1.0);
            out[i] = out[i].max(edge);
        }
    }
    out
}

/// One pass of the Felzenszwalb–Huttenlocher squared distance transform.
fn distance_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let qf = q as f64;
        let mut s;
        loop {
            let p = v[k] as f64;
            s = ((f[q] + qf * qf) - (f[v[k]] + p * p)) / (2.0 * qf - 2.0 * p);
            // z[0] is minus infinity, so this stops at k = 0 at the latest
            if s > z[k] || k == 0 {
                break;
            }
            k -= 1;
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0;
    for (q, out) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let diff = q as f64 - v[k] as f64;
        *out = diff * diff + f[v[k]];
    }
}

/// Bounds of the pixels that aren't (nearly) transparent: [x, y, w, h].
fn visible_bounds(img: &Image) -> Option<[u32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for y in 0..img.height {
        for x in 0..img.width {
            if img.rgba[((y * img.width + x) * 4 + 3) as usize] > 8 {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
    }
    (x1 > x0 && y1 > y0).then(|| [x0, y0, x1 - x0, y1 - y0])
}

/// Premultiplied RGBA, 0..1.
struct Canvas {
    w: u32,
    h: u32,
    px: Vec<[f32; 4]>,
}

impl Canvas {
    /// Paints `colour` with coverage `a` per pixel over what is there.
    fn blend(&mut self, mut paint: impl FnMut(u32, u32) -> (Rgba, f32)) {
        for y in 0..self.h {
            for x in 0..self.w {
                let (c, cover) = paint(x, y);
                let a = c[3] * cover;
                if a <= 0.0 {
                    continue;
                }
                let p = &mut self.px[(y * self.w + x) as usize];
                let keep = 1.0 - a;
                *p = [c[0] * a + p[0] * keep, c[1] * a + p[1] * keep, c[2] * a + p[2] * keep, a + p[3] * keep];
            }
        }
    }

    fn fill_rect(&mut self, r: Rect, c: Rgba) {
        let (x0, y0) = (r.x0.max(0.0) as u32, r.y0.max(0.0) as u32);
        let (x1, y1) = ((r.x1.max(0.0) as u32).min(self.w), (r.y1.max(0.0) as u32).min(self.h));
        self.blend(|x, y| (c, if x >= x0 && x < x1 && y >= y0 && y < y1 { 1.0 } else { 0.0 }));
    }

    /// The original, scaled up with bilinear filtering.
    fn draw_upscaled(&mut self, img: &Image, scale: u32) {
        let s = scale as f32;
        let at = |x: i64, y: i64| -> [f32; 4] {
            let (x, y) = (x.clamp(0, img.width as i64 - 1) as u32, y.clamp(0, img.height as i64 - 1) as u32);
            let p = &img.rgba[((y * img.width + x) * 4) as usize..][..4];
            let a = p[3] as f32 / 255.0;
            [p[0] as f32 / 255.0 * a, p[1] as f32 / 255.0 * a, p[2] as f32 / 255.0 * a, a]
        };
        for y in 0..self.h {
            for x in 0..self.w {
                let (fx, fy) = ((x as f32 + 0.5) / s - 0.5, (y as f32 + 0.5) / s - 0.5);
                let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
                let (tx, ty) = (fx - ix as f32, fy - iy as f32);
                let (a, b, c, d) = (at(ix, iy), at(ix + 1, iy), at(ix, iy + 1), at(ix + 1, iy + 1));
                self.px[(y * self.w + x) as usize] =
                    [0, 1, 2, 3].map(|i| (a[i] * (1.0 - tx) + b[i] * tx) * (1.0 - ty) + (c[i] * (1.0 - tx) + d[i] * tx) * ty);
            }
        }
    }

    fn into_image(self) -> Image {
        let rgba = self
            .px
            .iter()
            .flat_map(|p| {
                let a = p[3].clamp(0.0, 1.0);
                let un = |v: f32| if a > 0.0 { (v / a * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
                [un(p[0]), un(p[1]), un(p[2]), (a * 255.0).round() as u8]
            })
            .collect();
        Image { width: self.w, height: self.h, rgba }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fonts() -> FontSet {
        FontSet::load(Path::new("/nonexistent"))
    }

    #[test]
    fn builtin_definitions_parse() {
        let defs = TextDefs::load(Path::new("/nonexistent/text.toml"));
        assert!(defs.errors.is_empty(), "{:?}", defs.errors);
        assert_eq!(defs.get("BONUS/stageclear_ps2.gf").map(|d| d.text.as_str()), Some("STAGE CLEAR"));
        assert!(defs.paths().len() >= 11);
    }

    #[test]
    fn user_entries_replace_and_switch_off_builtin_ones() {
        let dir = std::env::temp_dir().join(format!("rh-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("text.toml");
        std::fs::write(
            &file,
            "[[texture]]\npath = \"bonus/stageclear_ps2.gf\"\ntext = \"WELL DONE\"\ncolor = \"#ff0000\"\n\n\
             [[texture]]\npath = \"bonus/en_crush_ps2.gf\"\nenabled = false\n\n\
             [[texture]]\npath = \"x.gf\"\ntext = \"X\"\ncolor = \"red\"\n",
        )
        .unwrap();
        let defs = TextDefs::load(&file);
        let stage = defs.get("bonus/stageclear_ps2.gf").unwrap();
        assert_eq!((stage.text.as_str(), stage.color[0]), ("WELL DONE", [1.0, 0.0, 0.0, 1.0]));
        assert!(defs.get("bonus/en_crush_ps2.gf").is_none() && defs.mentions("bonus/en_crush_ps2.gf"));
        // the bad entry is reported, the others still apply
        assert_eq!(defs.errors.len(), 1);
        assert!(defs.get("x.gf").is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn colours() {
        assert_eq!(colour("#ff8000"), Ok([1.0, 128.0 / 255.0, 0.0, 1.0]));
        assert_eq!(colour("#00000080").unwrap()[3], 128.0 / 255.0);
        assert!(colour("#ff80").is_err() && colour("blue").is_err());
    }

    #[test]
    fn distance_transform_matches_brute_force() {
        let (w, h) = (23u32, 17u32);
        let mut mask = vec![0.0f32; (w * h) as usize];
        for (x, y) in [(3, 4), (12, 9), (20, 2), (7, 15)] {
            mask[(y * w + x) as usize] = 1.0;
        }
        let region = Rect { x0: 0.0, y0: 0.0, x1: w as f32, y1: h as f32 };
        let grown = grow(&mask, w, h, region, 3.0);
        for y in 0..h {
            for x in 0..w {
                let d = [(3, 4), (12, 9), (20, 2), (7, 15)]
                    .iter()
                    .map(|&(px, py)| (((x as f32 - px as f32).powi(2) + (y as f32 - py as f32).powi(2)) as f32).sqrt())
                    .fold(f32::MAX, f32::min);
                let want = (3.5 - d).clamp(0.0, 1.0).max(mask[(y * w + x) as usize]);
                assert!((grown[(y * w + x) as usize] - want).abs() < 1e-4, "({x},{y})");
            }
        }
    }

    #[test]
    fn text_fills_the_original_text_area() {
        // a 64x32 original with its "text" in a band at y 4..12
        let mut rgba = vec![0u8; 64 * 32 * 4];
        for y in 4..12 {
            for x in 8..56 {
                rgba[(y * 64 + x) * 4 + 3] = 255;
            }
        }
        let original = Image { width: 64, height: 32, rgba };
        let def = TextTexture {
            path: "t.gf".into(),
            text: "HELLO".into(),
            font: Role::Titles,
            color: [[1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
            outline: Some(([0.0, 0.0, 0.0, 1.0], 1.0)),
            shadow: None,
            area: None,
            size: None,
            over_original: false,
            background: None,
            align: Align::Center,
        };
        let out = render(&def, &fonts(), &original);
        assert_eq!((out.width, out.height), (256, 128));
        let bounds = visible_bounds(&out).unwrap();
        // inside the band (scaled 4x: x 32..224, y 16..48), and filling most of it
        assert!(bounds[0] >= 32 && bounds[1] >= 16 && bounds[0] + bounds[2] <= 224 && bounds[1] + bounds[3] <= 48, "{bounds:?}");
        assert!(bounds[3] >= 24 || bounds[2] >= 150, "{bounds:?}");
        // the fill runs from yellow at the top to red at the bottom (the
        // outline is black, so fill pixels are the ones with red in them)
        let fill_rows: Vec<u8> = (0..out.height)
            .filter_map(|y| {
                (0..out.width)
                    .map(|x| &out.rgba[((y * out.width + x) * 4) as usize..][..4])
                    .find(|p| p[3] == 255 && p[0] > 200)
                    .map(|p| p[1])
            })
            .collect();
        let (top, bottom) = (fill_rows[0], fill_rows[fill_rows.len() - 1]);
        assert!(top > bottom + 100, "green at the top {top}, at the bottom {bottom}");
    }

    #[test]
    fn text_over_a_picture_covers_its_area_and_wraps() {
        // an opaque blue 80x60 picture; the text area is the band y 40..56
        let original = Image { width: 80, height: 60, rgba: [0u8, 0, 255, 255].repeat(80 * 60) };
        let def = TextTexture {
            path: "FRANCAIS/x.gf".into(),
            text: "one two three four five six seven eight".into(),
            font: Role::GameText,
            color: [[1.0; 4]; 2],
            outline: None,
            shadow: None,
            area: Some([4, 40, 72, 16]),
            size: Some(5.0),
            over_original: true,
            background: Some([0.0, 0.0, 0.0, 1.0]),
            align: Align::Center,
        };
        let out = render(&def, &fonts(), &original);
        assert_eq!((out.width, out.height), (320, 240));
        let px = |x: u32, y: u32| out.rgba[((y * out.width + x) * 4) as usize..][..4].to_vec();
        // the picture stays outside the area
        assert_eq!(px(10, 10), vec![0, 0, 255, 255]);
        // the area is black where there is no text, and has white text
        assert_eq!(px(17, 161), vec![0, 0, 0, 255]);
        let band: Vec<Vec<u8>> = (160..224).flat_map(|y| (16..304).map(move |x| (x, y))).map(|(x, y)| px(x, y)).collect();
        assert!(band.iter().any(|p| p[0] > 240 && p[1] > 240 && p[2] > 240));
        assert!(band.iter().all(|p| p[2] == p[0]), "nothing of the blue picture shows through");
        // too long for one line at this size: it wrapped onto at least two
        let lines = wrap(&fonts().get(Role::GameText).font, 20.0, &def.text, 72.0 * 4.0 - 2.0);
        assert!(lines.len() >= 2, "{lines:?}");
    }
}
