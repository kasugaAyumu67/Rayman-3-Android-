//! Texture viewer: browses the game's textures and is where they get reworked.
//! Any texture, or a whole folder, can be exported as PNG into the rework
//! folder; edited PNGs replace the originals. Textures that hold text are
//! generated from fonts (see `crate::text`). Changes show up as soon as files
//! are saved.
//!
//! Decoding runs on a worker thread; finished images are uploaded a few per frame.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use egui::{Color32, ColorImage, TextureHandle, TextureOptions, Vec2};
use r3_data::cnt::CntArchive;
use r3_data::gf;

use super::theme::*;
use crate::assets::{Assets, OriginalInfo, TextureSource};
use crate::data::GameData;
use crate::fonts::Role;
use crate::rework::ExportReport;

/// A texture: (archive index, entry index).
type Item = (usize, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    item: Item,
    /// Full size for the detail pane, or a thumbnail.
    full: bool,
    /// The original even when it is replaced.
    original: bool,
}

struct Decoded {
    key: Key,
    result: Result<(ColorImage, Info), String>,
}

#[derive(Clone)]
struct Info {
    source: TextureSource,
    width: u32,
    height: u32,
    original: OriginalInfo,
}

/// A list of textures in the side bar.
struct Collection {
    group: String,
    name: String,
    items: Vec<Item>,
}

/// The interface folders, listed first: (name, archive, folder; `None` = all).
const INTERFACE: [(&str, &str, Option<&str>); 5] = [
    ("menu", "tex32_1.cnt", Some("menu")),
    ("menupc", "tex32_1.cnt", Some("menupc")),
    ("texts", "tex32_1.cnt", Some("texts")),
    ("(root)", "tex32_1.cnt", Some("")),
    ("loading screens", "vignette.cnt", None),
];

/// The game's bitmap fonts, which the engine replaces with font roles.
const FONT_SHEETS: [(&str, Role); 2] = [("texts/typoray3.gf", Role::GameText), ("polices.gf", Role::SmallText)];

fn font_sheet(path: &str) -> Option<Role> {
    FONT_SHEETS.iter().find(|(p, _)| p.eq_ignore_ascii_case(path)).map(|(_, r)| *r)
}

struct Status {
    text: String,
    error: bool,
}

pub struct TextureViewer {
    archives: Vec<(String, Arc<CntArchive>)>,
    assets: Arc<Assets>,
    collections: Vec<Collection>,
    current: usize,
    selected: Option<Item>,
    show_original: bool,
    filter: String,
    requests: Sender<(Key, Arc<Assets>)>,
    results: Receiver<Decoded>,
    requested: HashSet<Key>,
    /// Requests sent to the worker and not answered yet.
    pending: usize,
    images: HashMap<Key, (TextureHandle, Info)>,
    errors: HashMap<Key, String>,
    export_tx: Sender<Status>,
    export_rx: Receiver<Status>,
    exporting: bool,
    status: Option<Status>,
}

impl TextureViewer {
    pub fn new(data: &GameData, assets: Arc<Assets>) -> Self {
        let archives = data.archives.clone();
        let collections = collections(&archives, &assets);
        let (requests, worker_rx) = channel::<(Key, Arc<Assets>)>();
        let (worker_tx, results) = channel::<Decoded>();
        let worker_archives = archives.clone();
        std::thread::Builder::new()
            .name("texture-decoder".into())
            .spawn(move || {
                for (key, assets) in worker_rx {
                    let result = load(&worker_archives, &assets, key);
                    if worker_tx.send(Decoded { key, result }).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn texture decoder");
        let (export_tx, export_rx) = channel();
        Self {
            archives,
            assets,
            collections,
            current: 0,
            selected: None,
            show_original: false,
            filter: String::new(),
            requests,
            results,
            requested: HashSet::new(),
            pending: 0,
            images: HashMap::new(),
            errors: HashMap::new(),
            export_tx,
            export_rx,
            exporting: false,
            status: None,
        }
    }

    /// Selects a folder by name, or a texture by its archive path (`menu/mnu_opti.gf`).
    pub fn select(&mut self, path: &str) {
        if let Some(ci) = self.collections.iter().position(|c| c.name == path) {
            self.current = ci;
            self.selected = None;
            return;
        }
        for (ci, c) in self.collections.iter().enumerate() {
            if let Some(&item) = c.items.iter().find(|&&(a, e)| self.entry(&(a, e)).path.eq_ignore_ascii_case(path)) {
                self.current = ci;
                self.selected = Some(item);
                return;
            }
        }
    }

    /// Switches to newer assets, redoing the textures they affect.
    pub fn set_assets(&mut self, assets: Arc<Assets>) {
        if assets.version == self.assets.version {
            return;
        }
        let changes = assets.changes_since(&self.assets);
        let texts_or_fonts = changes.texts || changes.fonts;
        let stale: Vec<Key> = self
            .requested
            .iter()
            .filter(|k| {
                let (name, path) = (&self.archives[k.item.0].0, &self.entry(&k.item).path);
                !k.original
                    && (changes.files.contains(&assets.rework.path_for(name, path))
                        || (texts_or_fonts && (self.assets.texts.mentions(path) || assets.texts.mentions(path))))
            })
            .copied()
            .collect();
        for key in stale {
            // decoded again on the next frame; the old image stays until then
            self.requested.remove(&key);
        }
        if changes.texts {
            let name = self.collections.get(self.current).map(|c| (c.group.clone(), c.name.clone()));
            self.collections = collections(&self.archives, &assets);
            self.current = name
                .and_then(|(g, n)| self.collections.iter().position(|c| c.group == g && c.name == n))
                .unwrap_or(0);
        }
        self.assets = assets;
    }

    fn entry(&self, (a, e): &Item) -> &r3_data::cnt::CntEntry {
        &self.archives[*a].1.entries()[*e]
    }

    fn source(&self, item: Item) -> TextureSource {
        self.assets.source(&self.archives[item.0].0, &self.entry(&item).path)
    }

    fn rework_path(&self, item: Item) -> PathBuf {
        self.assets.rework.path_for(&self.archives[item.0].0, &self.entry(&item).path)
    }

    fn request(&mut self, key: Key) {
        if self.requested.insert(key) && self.requests.send((key, self.assets.clone())).is_ok() {
            self.pending += 1;
        }
    }

    fn receive(&mut self, ctx: &egui::Context) {
        for _ in 0..24 {
            let Ok(d) = self.results.try_recv() else { break };
            self.pending = self.pending.saturating_sub(1);
            match d.result {
                Ok((image, info)) => {
                    let name = format!("tex-{:?}", d.key);
                    let handle = ctx.load_texture(name, image, TextureOptions::LINEAR);
                    self.errors.remove(&d.key);
                    self.images.insert(d.key, (handle, info));
                }
                Err(e) => {
                    self.images.remove(&d.key);
                    self.errors.insert(d.key, e);
                }
            }
        }
        if self.pending > 0 {
            ctx.request_repaint();
        }
        while let Ok(status) = self.export_rx.try_recv() {
            self.exporting = false;
            self.status = Some(status);
        }
    }

    fn export(&mut self, items: Vec<Item>) {
        let (archives, rework, tx) = (self.archives.clone(), self.assets.rework.clone(), self.export_tx.clone());
        let target = match items.as_slice() {
            [one] => self.rework_path(*one).parent().map(Path::to_path_buf).unwrap_or_default(),
            _ => rework.root().to_path_buf(),
        };
        self.exporting = true;
        self.status = Some(Status { text: format!("Exporting {} textures…", items.len()), error: false });
        std::thread::spawn(move || {
            let mut report = ExportReport::default();
            for (a, e) in items {
                rework.export_originals(&archives[a].0, &archives[a].1, [e], &mut report);
            }
            let mut text = match report.written {
                0 => "Nothing new to export.".to_owned(),
                1 => format!("Exported 1 texture to {}.", pretty_path(&target)),
                n => format!("Exported {n} textures to {}.", pretty_path(&target)),
            };
            if report.kept > 0 {
                text += &format!(" {} already in the rework folder, left as they are.", report.kept);
            }
            if let Some(first) = report.failed.first() {
                text += &format!(" {} failed: {first}", report.failed.len());
            }
            let _ = tx.send(Status { text, error: !report.failed.is_empty() });
        });
    }

    fn open(&mut self, path: &Path) {
        if let Err(e) = open_path(path) {
            self.status = Some(Status { text: format!("Could not open {}: {e}", pretty_path(path)), error: true });
        }
    }

    /// Opens the rework folder's `text.toml`, creating it with instructions first.
    fn edit_text_entries(&mut self) {
        let file = self.assets.rework.text_file();
        if !file.exists() {
            let made = file
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|_| std::fs::write(&file, crate::text::USER_FILE_TEMPLATE));
            if let Err(e) = made {
                self.status = Some(Status { text: format!("Could not create {}: {e}", pretty_path(&file)), error: true });
                return;
            }
        }
        self.open(&file);
    }

    pub fn show(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.receive(&ctx);

        let visible = self.visible_items();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Textures").font(display(40.0)));
            ui.add_space(24.0);
            ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter by name").desired_width(260.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Open rework folder").clicked() {
                    let root = self.assets.rework.root().to_path_buf();
                    let _ = std::fs::create_dir_all(&root);
                    self.open(&root);
                }
                let count = if visible.len() == 1 { "1 texture".to_owned() } else { format!("{} textures", visible.len()) };
                let button = egui::Button::new(format!("Export {count} for rework"));
                if ui.add_enabled(!self.exporting && !visible.is_empty(), button).clicked() {
                    self.export(visible.clone());
                }
            });
        });
        let problems: Vec<&String> = self.assets.texts.errors.iter().chain(&self.assets.fonts.errors).collect();
        let (text, color) = match (&self.status, problems.first()) {
            (Some(s), _) => (s.text.clone(), if s.error { BERRY } else { ACCENT }),
            (None, Some(problem)) => (problem.to_string(), BERRY),
            (None, None) => (
                format!("Reworked textures replace the originals. Rework folder: {}", pretty_path(self.assets.rework.root())),
                LILAC,
            ),
        };
        ui.label(egui::RichText::new(text).color(color).font(body(14.0)));
        ui.add_space(8.0);

        // three columns in fixed rects: collections | thumbnails | details
        let area = ui.available_rect_before_wrap();
        let list_w = 250.0;
        let detail_w = if self.selected.is_some() { 420.0 } else { 0.0 };
        let gap = 24.0;
        let list = egui::Rect::from_min_size(area.min, Vec2::new(list_w, area.height()));
        let grid_right = area.max.x - if detail_w > 0.0 { detail_w + gap } else { 0.0 };
        let grid = egui::Rect::from_min_max(egui::pos2(list.max.x + gap, area.min.y), egui::pos2(grid_right, area.max.y));
        let detail = egui::Rect::from_min_max(egui::pos2(grid_right + gap, area.min.y), area.max);
        let column = |r: egui::Rect| egui::UiBuilder::new().max_rect(r).layout(egui::Layout::top_down(egui::Align::Min));

        ui.scope_builder(column(list), |ui| self.collection_list(ui, list_w));
        ui.scope_builder(column(grid), |ui| self.grid(ui, &visible));
        if let Some(sel) = self.selected {
            ui.scope_builder(column(detail), |ui| self.detail(ui, sel));
        }
        ui.advance_cursor_after_rect(area);
    }

    /// Items of the current collection that match the filter.
    fn visible_items(&self) -> Vec<Item> {
        let filter = self.filter.to_lowercase();
        let Some(c) = self.collections.get(self.current) else { return Vec::new() };
        c.items
            .iter()
            .copied()
            .filter(|item| filter.is_empty() || self.entry(item).name().to_lowercase().contains(&filter))
            .collect()
    }

    fn collection_list(&mut self, ui: &mut egui::Ui, width: f32) {
        let mut clicked = None;
        egui::ScrollArea::vertical().id_salt("collections").show(ui, |ui| {
            ui.set_width(width - 12.0);
            let mut group = None;
            for (ci, c) in self.collections.iter().enumerate() {
                if group != Some(&c.group) {
                    if group.is_some() {
                        ui.add_space(10.0);
                    }
                    ui.label(egui::RichText::new(&c.group).font(semibold(15.0)).color(LILAC));
                    group = Some(&c.group);
                }
                let text = egui::RichText::new(format!("{}  {}", c.name, c.items.len()))
                    .color(if ci == self.current { ACCENT } else { MIST });
                if ui.add(egui::Button::new(text).frame(false)).clicked() {
                    clicked = Some(ci);
                }
            }
        });
        if let Some(ci) = clicked {
            self.current = ci;
            self.selected = None;
        }
    }

    fn grid(&mut self, ui: &mut egui::Ui, items: &[Item]) {
        let cell = 132.0;
        let cols = ((ui.available_width() / (cell + 12.0)) as usize).max(1);
        let rows = items.len().div_ceil(cols);
        egui::ScrollArea::vertical().id_salt("grid").show_rows(ui, cell + 34.0, rows, |ui, range| {
            for row in range {
                ui.horizontal(|ui| {
                    for &item in items.iter().skip(row * cols).take(cols) {
                        self.tile(ui, item, cell);
                    }
                });
                ui.add_space(4.0);
            }
        });
    }

    fn tile(&mut self, ui: &mut egui::Ui, item: Item, cell: f32) {
        let key = Key { item, full: false, original: false };
        self.request(key);
        let selected = self.selected == Some(item);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(cell, cell + 22.0), egui::Sense::click());
        let img_rect = egui::Rect::from_min_size(rect.min, Vec2::splat(cell));
        let bg = if selected { ACCENT } else if resp.hovered() { DUSK_HI } else { DUSK };
        let painter = ui.painter();
        painter.rect_filled(img_rect, 10.0, bg);
        if let Some((tex, info)) = self.images.get(&key) {
            let r = fit(img_rect.shrink(6.0), info.width, info.height);
            checker(painter, r);
            painter.image(tex.id(), r, full_uv(), Color32::WHITE);
        } else if self.errors.contains_key(&key) {
            painter.text(img_rect.center(), egui::Align2::CENTER_CENTER, "!", display(30.0), BERRY);
        }
        let path = &self.entry(&item).path;
        let badge = match self.source(item) {
            TextureSource::Reworked => Some(("reworked", ACCENT)),
            TextureSource::Text => Some(("from text", MIST)),
            TextureSource::Original => font_sheet(path).map(|_| ("font sheet", LILAC)),
        };
        if let Some((label, color)) = badge {
            let galley = painter.layout_no_wrap(label.to_owned(), semibold(12.0), NIGHT);
            let size = galley.size() + Vec2::new(16.0, 6.0);
            // bottom left: titles keep their text at the top of the texture
            let r = egui::Rect::from_min_size(egui::pos2(img_rect.min.x + 8.0, img_rect.max.y - 8.0 - size.y), size);
            painter.rect_filled(r, 10.0, color);
            painter.galley(r.min + Vec2::new(8.0, 3.0), galley, NIGHT);
        }
        let name = self.entry(&item).name();
        painter.text(
            egui::pos2(rect.min.x + 2.0, img_rect.max.y + 4.0),
            egui::Align2::LEFT_TOP,
            truncate(name.strip_suffix(".gf").unwrap_or(name), 17),
            body(13.0),
            if selected { ACCENT } else { LILAC },
        );
        if resp.clicked() {
            self.selected = if selected { None } else { Some(item) };
        }
    }

    fn detail(&mut self, ui: &mut egui::Ui, item: Item) {
        let entry = self.entry(&item).clone();
        let source = self.source(item);
        let rework_path = self.rework_path(item);
        ui.label(egui::RichText::new(entry.name()).font(display(28.0)));
        ui.label(egui::RichText::new(&entry.path).color(LILAC).font(body(14.0)));
        ui.add_space(6.0);
        let replaced = match source {
            TextureSource::Reworked => Some("Reworked"),
            TextureSource::Text => Some("From text"),
            TextureSource::Original => None,
        };
        if let Some(label) = replaced {
            let mut original = self.show_original;
            segmented(ui, &mut original, &[(label, false), ("Original", true)]);
            self.show_original = original;
            ui.add_space(6.0);
        }
        let key = Key { item, full: true, original: replaced.is_some() && self.show_original };
        self.request(key);
        match (self.images.get(&key), self.errors.get(&key)) {
            (Some((tex, info)), _) => {
                // fit the image into the pane, leaving room for the facts below it
                let top_left = ui.cursor().min;
                let bounds = egui::Rect::from_min_size(
                    top_left,
                    Vec2::new(ui.available_width(), (ui.available_height() - 170.0).max(120.0)),
                );
                let r = fit(bounds, info.width, info.height);
                let r = r.translate(top_left - r.min);
                ui.allocate_rect(r, egui::Sense::hover());
                checker(ui.painter(), r);
                ui.painter().image(tex.id(), r, full_uv(), Color32::WHITE);
                ui.add_space(8.0);
                let o = info.original;
                match info.source {
                    TextureSource::Original => {
                        let format = match o.format {
                            gf::GfFormat::Rgb888 => "24-bit colour",
                            gf::GfFormat::Argb8888 => "32-bit colour with alpha",
                            gf::GfFormat::Rgb565 => "16-bit colour",
                            gf::GfFormat::Argb4444 => "16-bit colour with alpha",
                        };
                        let levels = if o.levels == 1 { "1 mip level".to_owned() } else { format!("{} mip levels", o.levels) };
                        ui.label(format!("{} × {}, {format}, {levels}", o.width, o.height));
                    }
                    TextureSource::Reworked => {
                        ui.label(format!("{} × {}, reworked (original {} × {})", info.width, info.height, o.width, o.height));
                    }
                    TextureSource::Text => {
                        ui.label(format!("{} × {}, from text (original {} × {})", info.width, info.height, o.width, o.height));
                    }
                }
            }
            (None, Some(e)) => {
                ui.colored_label(BERRY, e);
            }
            _ => {
                ui.label(egui::RichText::new("Decoding…").color(LILAC));
            }
        }
        if let (TextureSource::Text, Some(def)) = (source, self.assets.texts.get(&entry.path)) {
            let font = self.assets.fonts.get(def.font);
            ui.label(
                egui::RichText::new(format!("“{}” in the {} font", def.text.replace('\n', " "), def.font.label().to_lowercase()))
                    .color(LILAC),
            );
            if let crate::fonts::Source::File(path) = &font.source {
                let shown = path.strip_prefix(self.assets.rework.root()).unwrap_or(path);
                ui.label(egui::RichText::new(format!("Font file: {}", shown.display())).color(LILAC).font(body(13.0)));
            }
        }
        if let (TextureSource::Original, Some(role)) = (source, font_sheet(&entry.path)) {
            ui.label(
                egui::RichText::new(format!(
                    "A bitmap font. The engine draws this text with the {} font instead; change it on the Fonts page.",
                    role.label().to_lowercase()
                ))
                .color(LILAC),
            );
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if source == TextureSource::Text && ui.button("Edit text").clicked() {
                self.edit_text_entries();
            }
            if source != TextureSource::Reworked && ui.add_enabled(!self.exporting, egui::Button::new("Export original for rework")).clicked() {
                self.export(vec![item]);
            }
            if source == TextureSource::Reworked && ui.button("Open folder").clicked() {
                let dir = rework_path.parent().map(Path::to_path_buf).unwrap_or_default();
                self.open(&dir);
            }
        });
        if source != TextureSource::Text {
            let shown = rework_path.strip_prefix(self.assets.rework.root()).unwrap_or(&rework_path);
            ui.label(egui::RichText::new(format!("Rework file: {}", shown.display())).color(LILAC).font(body(13.0)));
        }
    }
}

/// Side bar: the interface textures and the textures generated from text
/// first, then every folder of each tex32 archive.
fn collections(archives: &[(String, Arc<CntArchive>)], assets: &Assets) -> Vec<Collection> {
    let mut out = Vec::new();
    let add = |out: &mut Vec<Collection>, name: &str, items: Vec<Item>| {
        if !items.is_empty() {
            out.push(Collection { group: "Interface".into(), name: name.into(), items });
        }
    };
    let titles: Vec<Item> = assets
        .texts
        .paths()
        .iter()
        .filter_map(|path| {
            archives.iter().enumerate().find_map(|(a, (_, archive))| {
                archive.entries().iter().position(|e| e.path.eq_ignore_ascii_case(path)).map(|i| (a, i))
            })
        })
        .collect();
    add(&mut out, "from text", titles);
    for (name, archive, folder) in INTERFACE {
        let Some(a) = archives.iter().position(|(n, _)| n == archive) else { continue };
        let items = archives[a]
            .1
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, e)| folder.is_none_or(|f| e.dir() == f))
            .map(|(i, _)| (a, i))
            .collect();
        add(&mut out, name, items);
    }
    for (a, (name, archive)) in archives.iter().enumerate() {
        if !name.starts_with("tex32") {
            continue;
        }
        let mut folders: BTreeMap<&str, Vec<Item>> = BTreeMap::new();
        for (i, e) in archive.entries().iter().enumerate() {
            folders.entry(e.dir()).or_default().push((a, i));
        }
        for (folder, items) in folders {
            let folder = if folder.is_empty() { "(root)" } else { folder };
            out.push(Collection { group: name.clone(), name: folder.into(), items });
        }
    }
    out
}

/// Loads a texture for display, at most 128 pixels for thumbnails.
fn load(archives: &[(String, Arc<CntArchive>)], assets: &Assets, key: Key) -> Result<(ColorImage, Info), String> {
    let (name, archive) = &archives[key.item.0];
    let tex = assets.texture(name, archive, key.item.1, key.original)?;
    let full = &tex.mips[0];
    let info = Info { source: tex.source, width: full.width, height: full.height, original: tex.original };
    let image = if key.full {
        shrink_to(full, 2048)
    } else {
        let mip = tex.mips.iter().find(|m| m.width <= 128 && m.height <= 128).unwrap_or(full);
        shrink_to(mip, 128)
    };
    Ok((image, info))
}

/// The image as an egui image, box-filtered down by a whole factor if it is
/// larger than `max` pixels on a side.
fn shrink_to(img: &gf::Image, max: u32) -> ColorImage {
    let f = img.width.max(img.height).div_ceil(max).max(1);
    if f == 1 {
        return ColorImage::from_rgba_unmultiplied([img.width as usize, img.height as usize], &img.rgba);
    }
    let (w, h) = ((img.width / f).max(1), (img.height / f).max(1));
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            // average in premultiplied alpha, so transparent pixels add no colour
            let mut acc = [0u32; 4];
            let mut n = 0;
            for sy in (y * f)..((y + 1) * f).min(img.height) {
                for sx in (x * f)..((x + 1) * f).min(img.width) {
                    let p = &img.rgba[((sy * img.width + sx) * 4) as usize..][..4];
                    let a = p[3] as u32;
                    acc[0] += p[0] as u32 * a;
                    acc[1] += p[1] as u32 * a;
                    acc[2] += p[2] as u32 * a;
                    acc[3] += a;
                    n += 1;
                }
            }
            let o = ((y * w + x) * 4) as usize;
            if acc[3] > 0 {
                for c in 0..3 {
                    out[o + c] = (acc[c] / acc[3]) as u8;
                }
            }
            out[o + 3] = (acc[3] / n.max(1)) as u8;
        }
    }
    ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &out)
}

/// The largest rect with the image's aspect ratio inside `bounds`, centred.
fn fit(bounds: egui::Rect, width: u32, height: u32) -> egui::Rect {
    let aspect = width as f32 / height.max(1) as f32;
    let size = if bounds.width() / aspect <= bounds.height() {
        Vec2::new(bounds.width(), bounds.width() / aspect)
    } else {
        Vec2::new(bounds.height() * aspect, bounds.height())
    };
    egui::Rect::from_center_size(bounds.center(), size)
}

fn full_uv() -> egui::Rect {
    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
}

/// Checkerboard behind transparent images.
fn checker(painter: &egui::Painter, rect: egui::Rect) {
    let n = 8.0;
    let step = (rect.width().max(rect.height()) / n).max(6.0);
    painter.rect_filled(rect, 0.0, Color32::from_gray(70));
    let mut y = rect.min.y;
    let mut row = 0;
    while y < rect.max.y {
        let mut x = rect.min.x + if row % 2 == 0 { 0.0 } else { step };
        while x < rect.max.x {
            let r = egui::Rect::from_min_max(egui::pos2(x, y), egui::pos2((x + step).min(rect.max.x), (y + step).min(rect.max.y)));
            painter.rect_filled(r, 0.0, Color32::from_gray(95));
            x += step * 2.0;
        }
        y += step;
        row += 1;
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_owned() } else { s.chars().take(n - 1).chain(['…']).collect() }
}

/// A path for display, with the home folder shortened to `~`.
pub fn pretty_path(path: &Path) -> String {
    match dirs::home_dir().and_then(|home| path.strip_prefix(home).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// Opens a folder in the file manager, or a file in its default application.
pub fn open_path(path: &Path) -> std::io::Result<()> {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let mut child = std::process::Command::new(program).arg(path).spawn()?;
    // reap it when it exits
    std::thread::spawn(move || child.wait());
    Ok(())
}
