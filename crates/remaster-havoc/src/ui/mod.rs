//! Main menu and front-end screens drawn with egui.

mod levels;
mod textures;
pub mod theme;

use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use egui::{Align2, Key, Pos2, Rect, Vec2};
use theme::*;

use crate::assets::Assets;
use crate::data::GameData;
use crate::fonts::{Role, Source};
use crate::gamepad::{ControllerKind, GamepadFrame};
use crate::save::{self, SaveBank, SLOT_COUNT};
use crate::settings::{
    BindAction, BindKey, DlssMode, FpsCap, GraphicsQuality, KeyBindings, LightShadows, Settings,
};
use crate::updater::{self, UpdateState, Updater};
use crate::video::{self, FfmpegInstallState, FfmpegInstaller};

/// Things the menu asks the application to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Quit,
    /// Settings changed (already applied to the shared copy): apply and save.
    SettingsChanged,
    /// The game folder changed: reopen the data.
    ReloadData,
    /// Show a level in 3D (free camera, sandboxed — never modifies campaign saves).
    ViewLevel(String),
    /// Select a save slot (`0..SLOT_COUNT`).
    SelectSlot(usize),
    /// Start playing a new campaign in `slot` from `intro_10`.
    NewCampaign { slot: usize },
    /// Continue the campaign in `slot` from its saved checkpoint.
    ContinueCampaign { slot: usize },
    /// Load the most recent full-state quicksave (`F5`) directly from its exact spot.
    LoadQuicksave,
    /// Play or replay an unlocked campaign stage in `slot`.
    PlayCampaignStage { slot: usize, level: String, revisit: bool },
    /// Delete the save slot on disk.
    DeleteSlot(usize),
    /// Relaunch the freshly updated executable and exit this instance cleanly.
    RestartAfterUpdate(PathBuf),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Page {
    Home,
    Play,
    Options,
    Extras,
    Levels,
    Textures,
    Fonts,
    Quit,
}

const ENTRIES: [(&str, Page); 4] = [
    ("Play", Page::Play),
    ("Options", Page::Options),
    ("Extras", Page::Extras),
    ("Quit", Page::Quit),
];

impl Page {
    /// Pages that take the whole screen below the header.
    fn is_full_screen(self) -> bool {
        matches!(self, Page::Levels | Page::Textures)
    }

    /// Which primary left-hand entry owns this page.
    fn owner_entry(self) -> Option<Page> {
        match self {
            Page::Play => Some(Page::Play),
            Page::Options => Some(Page::Options),
            Page::Extras | Page::Levels | Page::Textures | Page::Fonts => Some(Page::Extras),
            Page::Quit => Some(Page::Quit),
            Page::Home => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrowseTarget {
    GameFolder,
    ReworkFolder,
}

pub struct Menu {
    page: Page,
    hover: usize,
    dot_y: Option<f32>,
    options_tab: usize,
    /// When on `Page::Home`, whether controller/keyboard focus is on the right hero panel
    /// (`true`) rather than the left sidebar (`false`).
    home_right_focused: bool,
    /// Focused interactive control index inside the `Page::Home` right panel.
    home_focus: usize,
    home_item_count: usize,
    /// Focused interactive row index inside `Page::Play`.
    play_focus: usize,
    play_item_count: usize,
    /// Focused interactive row index inside the active `Page::Options` tab.
    options_focus: usize,
    options_item_count: usize,
    /// Focused card index inside `Page::Extras` (`0..3`).
    extras_focus: usize,
    /// Focused button index inside `Page::Quit` (`0` = Quit, `1` = Stay).
    quit_focus: usize,
    /// True once controller or keyboard navigation has moved focus (shows crisp focus rings).
    focus_visible: bool,
    folder_edit: String,
    rework_edit: String,
    browse_rx: Option<(BrowseTarget, Receiver<Option<PathBuf>>)>,
    browse_note: Option<String>,
    textures: Option<textures::TextureViewer>,
    levels: Option<levels::LevelBrowser>,
    /// Inline confirmation state before deleting a save slot.
    confirm_delete_slot: Option<usize>,
    /// Inline confirmation state before overwriting an occupied save slot with a new campaign.
    confirm_overwrite_slot: Option<usize>,
    /// Expanded world (`1..=9`) in the Play page campaign progression list.
    expanded_world: Option<u8>,
    /// Active keybind rebind listener inside Options → Controls.
    rebinding_action: Option<BindAction>,
    /// Cached FFmpeg availability for `.bik` video cutscenes (`Options → Data & Updates`).
    ffmpeg_available: Option<bool>,
    /// Background 1-click FFmpeg installer for Windows / macOS.
    ffmpeg_installer: FfmpegInstaller,
    /// Background GitHub version check & automatic updater.
    updater: Updater,
}

impl Menu {
    pub fn new(settings: &Settings) -> Self {
        Self {
            page: Page::Home,
            hover: 0,
            dot_y: None,
            options_tab: 0,
            home_right_focused: false,
            home_focus: 0,
            home_item_count: 1,
            play_focus: 0,
            play_item_count: 1,
            options_focus: 0,
            options_item_count: 1,
            extras_focus: 0,
            quit_focus: 0,
            focus_visible: false,
            folder_edit: settings.game_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            rework_edit: settings.rework().root().display().to_string(),
            browse_rx: None,
            browse_note: None,
            textures: None,
            levels: None,
            confirm_delete_slot: None,
            confirm_overwrite_slot: None,
            expanded_world: None,
            rebinding_action: None,
            ffmpeg_available: None,
            ffmpeg_installer: FfmpegInstaller::new(),
            updater: Updater::new(),
        }
    }

    /// Triggers the non-blocking startup version check against GitHub Releases.
    pub fn start_startup_update_check(&mut self) {
        self.updater.start_check(false);
    }

    /// Simulates an available newer release for UI inspection (`--dev-update-banner`).
    pub fn simulate_update_banner(&mut self, version: &str) {
        self.updater.simulate_available(version);
    }

    /// Records a relaunch error if spawning the newly updated binary fails.
    pub fn note_relaunch_failed(&mut self, message: String) {
        self.updater.banner_dismissed = false;
        self.updater.state = UpdateState::Failed {
            message,
            manual: true,
            retry_info: None,
        };
    }

    /// Opens a page by name (CLI option `--page`).
    pub fn open(&mut self, page: &str, data: &Result<GameData, String>, assets: &Arc<Assets>) {
        self.home_right_focused = false;
        self.home_focus = 0;
        self.play_focus = 0;
        self.options_focus = 0;
        self.extras_focus = 0;
        self.quit_focus = 0;
        self.page = match page {
            "play" => Page::Play,
            "extras" => Page::Extras,
            "levels" => Page::Levels,
            "textures" => Page::Textures,
            "fonts" => Page::Fonts,
            "options" => {
                self.options_tab = 0;
                Page::Options
            }
            "audio" | "sound" => {
                self.options_tab = 1;
                Page::Options
            }
            "controls" => {
                self.options_tab = 2;
                Page::Options
            }
            "data" | "folder" | "updates" => {
                self.options_tab = 3;
                Page::Options
            }
            _ => Page::Home,
        };
        match (self.page, data) {
            (Page::Textures, Ok(d)) => {
                self.textures.get_or_insert_with(|| textures::TextureViewer::new(d, assets.clone()));
            }
            (Page::Levels, Ok(d)) => {
                self.levels.get_or_insert_with(|| levels::LevelBrowser::new(d));
            }
            _ => {}
        }
    }

    /// Selects something on the open page (CLI option `--select`): a
    /// texture folder or texture, or a level.
    pub fn select(&mut self, what: &str) {
        match self.page {
            Page::Textures => {
                if let Some(t) = &mut self.textures {
                    t.select(what);
                }
            }
            Page::Levels => {
                if let Some(l) = &mut self.levels {
                    l.select(what);
                }
            }
            _ => {}
        }
    }

    /// The game data was (re)opened.
    pub fn data_changed(&mut self) {
        self.textures = None;
        self.levels = None;
    }

    fn start_folder_browse(&mut self, target: BrowseTarget, title: &'static str, initial: Option<PathBuf>) {
        if self.browse_rx.is_some() {
            return;
        }
        self.browse_note = None;
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("folder-picker".into())
            .spawn(move || {
                let picked = pick_folder_native(title, initial.as_deref());
                let _ = tx.send(picked);
            })
            .ok();
        self.browse_rx = Some((target, rx));
    }

    fn poll_folder_browse(&mut self, settings: &mut Settings, actions: &mut Vec<Action>) {
        let Some((target, rx)) = &self.browse_rx else { return };
        let target = *target;
        match rx.try_recv() {
            Ok(Some(path)) => {
                self.browse_rx = None;
                self.browse_note = None;
                match target {
                    BrowseTarget::GameFolder => {
                        self.folder_edit = path.display().to_string();
                        settings.game_dir = Some(path);
                        actions.push(Action::ReloadData);
                    }
                    BrowseTarget::ReworkFolder => {
                        self.rework_edit = path.display().to_string();
                        settings.rework_dir = (path != crate::rework::Rework::default_root()).then_some(path);
                        actions.push(Action::ReloadData);
                    }
                }
            }
            Ok(None) => {
                self.browse_rx = None;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.browse_rx = None;
                self.browse_note = Some("No system folder dialog available — paste the folder path above.".to_owned());
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        data: &Result<GameData, String>,
        assets: &Arc<Assets>,
        saves: &SaveBank,
        dlss_available: bool,
        pad: GamepadFrame,
        controller_name: Option<&str>,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        self.poll_folder_browse(settings, &mut actions);
        if self.updater.poll(settings.updates.auto_update) {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(80));
        }
        if let Some(exe) = self.updater.take_auto_relaunch() {
            actions.push(Action::RestartAfterUpdate(exe));
        }
        let (ff_busy, ff_installed) = self.ffmpeg_installer.poll();
        if ff_busy {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(120));
        }
        if ff_installed {
            self.ffmpeg_available = Some(true);
        }

        let screen = ui.max_rect();
        let painter = ui.painter().clone();

        // Background: rich night gradient with a warm violet top-right glow
        painter.rect_filled(screen, 0.0, NIGHT);
        let mesh = {
            let mut m = egui::Mesh::default();
            let i = m.vertices.len() as u32;
            m.colored_vertex(screen.left_top(), NIGHT);
            m.colored_vertex(screen.right_top(), NIGHT);
            m.colored_vertex(screen.right_bottom(), NIGHT_DEEP);
            m.colored_vertex(screen.left_bottom(), NIGHT_DEEP);
            m.add_triangle(i, i + 1, i + 2);
            m.add_triangle(i, i + 2, i + 3);
            m
        };
        painter.add(egui::Shape::mesh(mesh));
        let glow = Pos2::new(screen.min.x + screen.width() * 0.82, screen.min.y + screen.height() * 0.14);
        for k in (1..=36).rev() {
            painter.circle_filled(glow, 16.0 * k as f32, egui::Color32::from_rgba_unmultiplied(0x6b, 0x4f, 0xa8, 3));
        }

        let left = screen.min.x + (screen.width() * 0.06).max(36.0);
        let top = screen.min.y + (screen.height() * 0.075).max(32.0);
        painter.text(Pos2::new(left - 2.0, top), Align2::LEFT_TOP, "Remaster Havoc", display(62.0), MIST);
        painter.text(
            Pos2::new(left, top + 70.0),
            Align2::LEFT_TOP,
            "Rayman 3: Hoodlum Havoc · Remastered",
            semibold(17.0),
            ACCENT,
        );

        // Keyboard + controller navigation (suppress arrow/enter nav while typing in a TextEdit or rebinding)
        let typing = ui.ctx().egui_wants_keyboard_input() || self.rebinding_action.is_some();
        let (kb_up, kb_down, kb_left, kb_right, kb_enter, kb_esc, mouse_moved) = ui.input(|i| {
            (
                !typing && i.key_pressed(Key::ArrowUp),
                !typing && i.key_pressed(Key::ArrowDown),
                !typing && i.key_pressed(Key::ArrowLeft),
                !typing && i.key_pressed(Key::ArrowRight),
                !typing && i.key_pressed(Key::Enter),
                i.key_pressed(Key::Escape),
                i.pointer.delta().length_sq() > 9.0,
            )
        });
        let up = kb_up || (!self.rebinding_action.is_some() && pad.nav_up);
        let down = kb_down || (!self.rebinding_action.is_some() && pad.nav_down);
        let nav_left = kb_left || (!self.rebinding_action.is_some() && pad.nav_left);
        let nav_right = kb_right || (!self.rebinding_action.is_some() && pad.nav_right);
        let enter = kb_enter || (!self.rebinding_action.is_some() && pad.south_pressed);
        let esc = kb_esc || (!self.rebinding_action.is_some() && pad.east_pressed);
        if up || down || nav_left || nav_right || pad.l1_pressed || pad.r1_pressed || pad.south_pressed {
            self.focus_visible = true;
        } else if mouse_moved && !pad.active_this_frame {
            self.focus_visible = false;
        }
        if pad.connected {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(16));
        }
        let mut back_consumed = false;
        if esc {
            if self.rebinding_action.is_some() {
                self.rebinding_action = None;
                back_consumed = true;
            } else if self.page == Page::Home && self.home_right_focused {
                self.home_right_focused = false;
                back_consumed = true;
            } else if self.page == Page::Play && (self.confirm_delete_slot.is_some() || self.confirm_overwrite_slot.is_some()) {
                self.confirm_delete_slot = None;
                self.confirm_overwrite_slot = None;
                back_consumed = true;
            } else if self.page == Page::Play && self.expanded_world.is_some() {
                self.expanded_world = None;
                back_consumed = true;
            } else if self.page != Page::Home {
                self.page = match self.page {
                    Page::Levels | Page::Textures | Page::Fonts => Page::Extras,
                    _ => Page::Home,
                };
                self.home_right_focused = false;
                back_consumed = true;
            }
        }
        let nav_open = self.page != Page::Home && !self.page.is_full_screen();
        let mut clicked = None;
        let mut page_nav = PageNav {
            up: false,
            down: false,
            left: false,
            right: false,
            activate: false,
            show_focus: self.focus_visible || pad.connected,
        };
        if !back_consumed {
            if self.page == Page::Home && !self.home_right_focused {
                if down {
                    self.hover = (self.hover + 1) % ENTRIES.len();
                }
                if up {
                    self.hover = (self.hover + ENTRIES.len() - 1) % ENTRIES.len();
                }
                if nav_right {
                    self.home_right_focused = true;
                    self.home_focus = 0;
                    self.focus_visible = true;
                } else if enter {
                    clicked = Some(self.hover);
                }
            } else {
                page_nav.up = up;
                page_nav.down = down;
                page_nav.left = nav_left;
                page_nav.right = nav_right;
                page_nav.activate = enter;
            }
        }

        // Full-screen Extras tools (Level Explorer & Texture Studio)
        if self.page.is_full_screen() {
            let area = Rect::from_min_max(
                Pos2::new(left, top + 114.0),
                Pos2::new(screen.max.x - 36.0, screen.max.y - 54.0),
            );
            match data {
                Ok(d) if self.page == Page::Textures => {
                    let viewer = self.textures.get_or_insert_with(|| textures::TextureViewer::new(d, assets.clone()));
                    viewer.set_assets(assets.clone());
                    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| viewer.show(ui));
                }
                Ok(d) => {
                    let browser = self.levels.get_or_insert_with(|| levels::LevelBrowser::new(d));
                    if let Some(name) = ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| browser.show(ui)).inner {
                        actions.push(Action::ViewLevel(name));
                    }
                }
                Err(e) => {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                        ui.colored_label(BERRY, e);
                    });
                }
            }
            let back_rect = Rect::from_min_size(Pos2::new(left, screen.max.y - 44.0), Vec2::new(176.0, 30.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(back_rect), |ui| {
                if ui
                    .add(egui::Button::new(egui::RichText::new("Back to Extras (Esc)").font(semibold(13.5)).color(MIST)).fill(DUSK))
                    .clicked()
                {
                    self.page = Page::Extras;
                }
            });
            return actions;
        }

        // Left navigation column
        let y0 = top + 152.0;
        let step = 62.0;
        let x = left + 34.0;
        let mut mouse_hover = None;
        for (i, (label, page)) in ENTRIES.iter().enumerate() {
            let pos = Pos2::new(x, y0 + i as f32 * step);
            let galley = painter.layout_no_wrap(label.to_string(), display(40.0), MIST);
            let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(40.0, 0.0));
            let resp = ui.interact(rect, ui.scope_id().with(("entry", i)), egui::Sense::click());
            if resp.hovered() {
                mouse_hover = Some(i);
            }
            if resp.clicked() {
                clicked = Some(i);
            }
            let active = if nav_open {
                self.page.owner_entry() == Some(*page)
            } else {
                !self.home_right_focused && i == self.hover
            };
            painter.text(
                pos,
                Align2::LEFT_TOP,
                label,
                display(40.0),
                if active { MIST } else { LILAC.gamma_multiply(0.88) },
            );
        }
        if let (Some(i), false) = (mouse_hover, nav_open) {
            self.hover = i;
            if mouse_moved {
                self.home_right_focused = false;
            }
        }
        if let Some(i) = clicked {
            let page = ENTRIES[i].1;
            self.hover = i;
            self.home_right_focused = false;
            self.options_focus = 0;
            self.play_focus = 0;
            self.extras_focus = 0;
            self.quit_focus = 0;
            self.page = if self.page == page { Page::Home } else { page };
        }
        let dot_index = if nav_open {
            self.page
                .owner_entry()
                .and_then(|owner| ENTRIES.iter().position(|(_, p)| *p == owner))
                .unwrap_or(0)
        } else {
            self.hover
        };
        let target = y0 + dot_index as f32 * step + 23.0;
        let dt = ui.input(|i| i.stable_dt).min(0.1);
        let y = self.dot_y.get_or_insert(target);
        *y += (target - *y) * (1.0 - (-dt * 14.0).exp());
        if (*y - target).abs() > 0.5 {
            ui.ctx().request_repaint();
        }
        let t = ui.input(|i| i.time) as f32;
        let dot_alpha: f32 = if self.page == Page::Home && self.home_right_focused { 0.35 } else { 1.0 };
        glow_dot(&painter, Pos2::new(left + 11.0, *y), 7.5 * dot_alpha.max(0.75), (1.0 + 0.12 * (t * 2.4).sin()) * dot_alpha);
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));

        // Right content column: starts cleanly below the header, with generous horizontal room
        let right_x = (screen.min.x + screen.width() * 0.31).max(left + 230.0);
        let right = Rect::from_min_max(
            Pos2::new(right_x, top + 116.0),
            Pos2::new(screen.max.x - (screen.width() * 0.05).max(32.0), screen.max.y - 54.0),
        );

        ui.scope_builder(egui::UiBuilder::new().max_rect(right), |ui| match self.page {
            Page::Home => self.home_page(ui, settings, data, saves, page_nav, &mut actions),
            Page::Play => self.play_page(ui, data, saves, pad, page_nav, &mut actions),
            Page::Extras => self.extras_page(ui, data, assets, page_nav),
            Page::Fonts => self.fonts_page(ui, assets),
            Page::Options => {
                if self.rebinding_action.is_none() {
                    if pad.l1_pressed {
                        self.options_tab = (self.options_tab + 3) % 4;
                        self.options_focus = 0;
                    }
                    if pad.r1_pressed {
                        self.options_tab = (self.options_tab + 1) % 4;
                        self.options_focus = 0;
                    }
                } else if let Some(captured) = ui.input(BindKey::capture_from_egui) {
                    if let Some(act) = self.rebinding_action.take() {
                        act.set(&mut settings.keybinds, captured);
                        actions.push(Action::SettingsChanged);
                    }
                }
                if let Some(a) = self.options(ui, settings, data, dlss_available, pad, page_nav, controller_name) {
                    actions.push(a);
                }
            }
            Page::Quit => {
                if page_nav.left || page_nav.right || page_nav.up || page_nav.down {
                    self.quit_focus = 1 - self.quit_focus;
                }
                let show_f = page_nav.show_focus;
                ui.add_space(76.0);
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.85))
                    .stroke(egui::Stroke::new(1.0, DUSK_HI))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(28, 24))
                    .show(ui, |ui| {
                        ui.set_max_width(420.0);
                        ui.label(egui::RichText::new("Quit Remaster Havoc?").font(display(34.0)).color(MIST));
                        ui.add_space(6.0);
                        ui.label(egui::RichText::new("Your settings and campaign progress are saved automatically.").font(body(15.0)).color(LILAC));
                        ui.add_space(18.0);
                        ui.horizontal(|ui| {
                            let f_quit = show_f && self.quit_focus == 0;
                            let f_stay = show_f && self.quit_focus == 1;
                            let q_resp = ui.add(
                                egui::Button::new(egui::RichText::new("Quit to Desktop").color(NIGHT).font(semibold(15.5)))
                                    .fill(BERRY)
                                    .stroke(if f_quit { egui::Stroke::new(2.5, MIST) } else { egui::Stroke::NONE }),
                            );
                            if q_resp.hovered() {
                                self.quit_focus = 0;
                            }
                            if q_resp.clicked() || (page_nav.activate && self.quit_focus == 0) {
                                actions.push(Action::Quit);
                            }
                            let s_resp = ui.add(
                                egui::Button::new(egui::RichText::new("Stay").color(MIST).font(semibold(15.0)))
                                    .fill(if f_stay { DUSK_HI } else { DUSK })
                                    .stroke(if f_stay { egui::Stroke::new(2.5, ACCENT) } else { egui::Stroke::NONE }),
                            );
                            if s_resp.hovered() {
                                self.quit_focus = 1;
                            }
                            if s_resp.clicked() || (page_nav.activate && self.quit_focus == 1) {
                                self.page = Page::Home;
                            }
                        });
                    });
            }
            Page::Levels | Page::Textures => {}
        });

        // Clean footer: context-aware navigation hint on left, GitHub link + version + interactive update status on right
        let nav_hint = if pad.connected {
            let ps = pad.kind == ControllerKind::PlayStation;
            let nin = pad.kind == ControllerKind::Nintendo;
            let (confirm, back, bumpers) = if ps {
                ("Cross", "Circle", "L1/R1")
            } else if nin {
                ("B", "A", "L/R")
            } else {
                ("A", "B", "LB/RB")
            };
            match self.page {
                Page::Home if !self.home_right_focused => {
                    format!("D-Pad ↑↓ Menu · → Quick Actions · {confirm} Open")
                }
                Page::Home => format!("D-Pad ↑↓ Select · {confirm} Confirm · ← / {back} Menu"),
                Page::Options => format!("{bumpers} Tab · D-Pad ↑↓ Row · ←→ Adjust · {confirm} Toggle · {back} Back"),
                Page::Play => format!("{bumpers} Save Slot · D-Pad ↑↓ Select · → Expand · {confirm} Play · {back} Back"),
                _ => format!("D-Pad / Stick Navigate · {confirm} Select · {back} Back"),
            }
        } else {
            match self.page {
                Page::Home => "↑↓ Menu · → Right Panel · Enter Select · Esc Back".to_owned(),
                Page::Options => "↑↓ Row · ←→ Adjust · Enter Toggle · Esc Back".to_owned(),
                _ => "↑↓ Navigate · Enter Select · Esc Back".to_owned(),
            }
        };
        painter.text(
            Pos2::new(left, screen.max.y - 26.0),
            Align2::LEFT_CENTER,
            nav_hint,
            body(13.0),
            LILAC.gamma_multiply(0.68),
        );

        let right_edge = screen.max.x - 36.0;
        let footer_y = screen.max.y - 26.0;

        // Interactive version/update status indicator on far right of footer
        let (status_label, status_col, status_tip, status_clickable) = match &self.updater.state {
            UpdateState::Checking { .. } => (
                "Checking updates…".to_owned(),
                LILAC.gamma_multiply(0.82),
                "Checking GitHub for newer releases…".to_owned(),
                false,
            ),
            UpdateState::Available(info) => (
                format!("Update {} available", info.tag_name),
                ACCENT,
                format!("Update {} available — click to view or install automatically", info.tag_name),
                true,
            ),
            UpdateState::Downloading { downloaded, total, .. } => {
                let pct = if *total > 0 { ((*downloaded as f64 / *total as f64) * 100.0).min(100.0) as u32 } else { 0 };
                (
                    format!("Updating… {pct}%"),
                    ACCENT,
                    "Downloading update in background…".to_owned(),
                    true,
                )
            }
            UpdateState::Installing { .. } => (
                "Installing update…".to_owned(),
                ACCENT,
                "Verifying and installing updated binary…".to_owned(),
                false,
            ),
            UpdateState::ReadyToRestart { version, .. } => (
                format!("Restart to apply v{version}"),
                EMERALD,
                format!("Remaster Havoc v{version} is installed — click to restart now"),
                true,
            ),
            UpdateState::UpToDate { latest, .. } => {
                let tip = match latest {
                    Some(tag) => format!("Up to date (latest on GitHub: {tag}) · Click to check again"),
                    None => "Up to date · Click to check GitHub for updates".to_owned(),
                };
                ("Up to date".to_owned(), EMERALD.gamma_multiply(0.85), tip, true)
            }
            UpdateState::Failed { message, .. } => (
                "Check updates".to_owned(),
                LILAC.gamma_multiply(0.84),
                format!("{message} · Click to retry"),
                true,
            ),
            UpdateState::Idle => (
                "Check updates".to_owned(),
                LILAC.gamma_multiply(0.84),
                "Click to check GitHub for a newer release".to_owned(),
                true,
            ),
        };
        let status_size = painter
            .layout_no_wrap(status_label.clone(), semibold(13.0), status_col)
            .size();
        let status_pos = Pos2::new(right_edge - status_size.x, footer_y - status_size.y * 0.5);
        let status_rect = Rect::from_min_size(status_pos, status_size).expand2(Vec2::new(5.0, 3.0));
        let status_resp = ui
            .interact(
                status_rect,
                ui.scope_id().with("footer_update_status"),
                if status_clickable { egui::Sense::click() } else { egui::Sense::hover() },
            )
            .on_hover_text(status_tip);
        let status_resp = if status_clickable {
            status_resp.on_hover_cursor(egui::CursorIcon::PointingHand)
        } else {
            status_resp
        };
        let draw_col = if status_clickable && status_resp.hovered() { MIST } else { status_col };
        let status_galley = painter.layout_no_wrap(status_label, semibold(13.0), draw_col);
        painter.galley(status_pos, status_galley, draw_col);
        if status_clickable && status_resp.hovered() {
            let uy = status_pos.y + status_size.y + 1.0;
            painter.line_segment(
                [Pos2::new(status_pos.x, uy), Pos2::new(status_pos.x + status_size.x, uy)],
                egui::Stroke::new(1.0, draw_col.gamma_multiply(0.85)),
            );
        }
        if status_resp.clicked() {
            match &self.updater.state {
                UpdateState::Available(_) | UpdateState::Downloading { .. } => {
                    self.updater.banner_dismissed = false;
                    self.page = Page::Home;
                }
                UpdateState::ReadyToRestart { exe_path, .. } => {
                    actions.push(Action::RestartAfterUpdate(exe_path.clone()));
                }
                UpdateState::Idle | UpdateState::UpToDate { .. } | UpdateState::Failed { .. } => {
                    self.updater.start_check(true);
                }
                UpdateState::Checking { .. } | UpdateState::Installing { .. } => {}
            }
        }

        let version_text = concat!("  ·  Remaster Havoc v", env!("CARGO_PKG_VERSION"), "  ·  ");
        let version_galley = painter.layout_no_wrap(
            version_text.to_owned(),
            body(13.0),
            LILAC.gamma_multiply(0.68),
        );
        let version_pos = Pos2::new(status_pos.x - version_galley.size().x, footer_y - version_galley.size().y * 0.5);
        painter.galley(version_pos, version_galley, LILAC.gamma_multiply(0.68));

        const REPO_LABEL: &str = "github.com/JaChriCaeTob/remaster-havoc";
        const REPO_URL: &str = "https://github.com/JaChriCaeTob/remaster-havoc";
        let link_size = painter
            .layout_no_wrap(REPO_LABEL.to_owned(), semibold(13.0), MIST)
            .size();
        let link_pos = Pos2::new(version_pos.x - link_size.x, footer_y - link_size.y * 0.5);
        let link_rect = Rect::from_min_size(link_pos, link_size).expand2(Vec2::new(4.0, 3.0));
        let link_resp = ui
            .interact(link_rect, ui.scope_id().with("github_credit"), egui::Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(REPO_URL);
        let link_col = if link_resp.hovered() {
            ACCENT
        } else {
            LILAC.gamma_multiply(0.84)
        };
        let link_galley = painter.layout_no_wrap(REPO_LABEL.to_owned(), semibold(13.0), link_col);
        painter.galley(link_pos, link_galley, link_col);
        if link_resp.hovered() {
            let uy = link_pos.y + link_size.y + 1.0;
            painter.line_segment(
                [Pos2::new(link_pos.x, uy), Pos2::new(link_pos.x + link_size.x, uy)],
                egui::Stroke::new(1.0, ACCENT.gamma_multiply(0.85)),
            );
        }
        if link_resp.clicked() {
            open_external_url(REPO_URL);
        }
        actions
    }

    fn update_banner(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        panel_w: f32,
        nav: &mut RowNav,
        actions: &mut Vec<Action>,
    ) {
        let mut start_download: Option<updater::UpdateInfo> = None;
        let mut cancel_download = false;
        let mut retry_check = false;
        let mut dismiss = false;
        let mut open_url: Option<String> = None;
        let mut restart_path: Option<PathBuf> = None;
        let mut auto_before = settings.updates.auto_update;

        match &self.updater.state {
            UpdateState::Available(info) if !self.updater.banner_dismissed => {
                let warn_amber = egui::Color32::from_rgb(0xff, 0xa8, 0x38);
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(0x3a, 0x25, 0x45).gamma_multiply(0.96))
                    .stroke(egui::Stroke::new(1.5, warn_amber.gamma_multiply(0.85)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(20, 15))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 40.0).max(260.0));
                        ui.horizontal(|ui| {
                            status_pill(ui, "Outdated Version Warning", warn_amber);
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(format!("v{} → {}", updater::CURRENT_VERSION, info.tag_name))
                                        .font(semibold(13.5))
                                        .color(ACCENT),
                                );
                            });
                        });
                        ui.add_space(7.0);
                        ui.label(
                            egui::RichText::new(format!("Remaster Havoc {} is available", info.tag_name))
                                .font(semibold(18.0))
                                .color(MIST),
                        );
                        let desc = if !info.summary.is_empty() {
                            info.summary.clone()
                        } else {
                            "A newer release is available on GitHub. Your saves, settings, and Rayman 3 files are preserved.".to_owned()
                        };
                        ui.label(egui::RichText::new(desc).font(body(13.5)).color(LILAC));
                        ui.add_space(10.0);
                        ui.horizontal_wrapped(|ui| {
                            let f_upd = nav.slot();
                            if let Some(asset) = &info.asset {
                                let label = if asset.size > 0 {
                                    format!("Update & Restart ({})", updater::format_bytes(asset.size))
                                } else {
                                    "Update & Restart".to_owned()
                                };
                                let resp = primary_button(ui, &label);
                                if f_upd.apply_ring(ui, &resp) || resp.clicked() {
                                    start_download = Some(info.clone());
                                }
                            } else {
                                let resp = primary_button(ui, "Check Again");
                                if f_upd.apply_ring(ui, &resp) || resp.clicked() {
                                    retry_check = true;
                                }
                            }
                            let f_rn = nav.slot();
                            let rn_resp = ui.button("Release Notes");
                            if f_rn.apply_ring(ui, &rn_resp) || rn_resp.clicked() {
                                open_url = Some(info.html_url.clone());
                            }
                            let f_dis = nav.slot();
                            let dis_resp = ui.button("Dismiss");
                            if f_dis.apply_ring(ui, &dis_resp) || dis_resp.clicked() {
                                dismiss = true;
                            }
                        });
                        if info.asset.is_none() {
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new("Release package for this platform is still building — click Check Again in a moment.")
                                    .font(body(12.5))
                                    .color(LILAC.gamma_multiply(0.82)),
                            );
                        }
                        ui.add_space(8.0);
                        let f_auto = nav.slot();
                        if f_auto.activate {
                            auto_before = !auto_before;
                        }
                        let auto_row = ui.horizontal(|ui| {
                            toggle(ui, &mut auto_before);
                            ui.label(
                                egui::RichText::new("Update automatically on startup for future releases")
                                    .font(body(13.0))
                                    .color(if f_auto.highlight { ACCENT } else { LILAC }),
                            );
                        });
                        if f_auto.highlight {
                            paint_focus_ring(ui, auto_row.response.rect.expand2(Vec2::new(4.0, 2.0)), 6.0);
                        }
                        if f_auto.should_scroll {
                            ui.scroll_to_rect(auto_row.response.rect.expand(14.0), None);
                        }
                    });
                ui.add_space(12.0);
            }
            UpdateState::Downloading { info, downloaded, total } => {
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.95))
                    .stroke(egui::Stroke::new(1.5, ACCENT.gamma_multiply(0.75)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(20, 15))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 40.0).max(260.0));
                        let frac = if *total > 0 { (*downloaded as f32 / *total as f32).clamp(0.0, 1.0) } else { 0.0 };
                        let pct = (frac * 100.0).round() as u32;
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("Downloading Remaster Havoc {}…", info.tag_name))
                                    .font(semibold(16.5))
                                    .color(MIST),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let prog = if *total > 0 {
                                    format!("{} / {} ({pct}%)", updater::format_bytes(*downloaded), updater::format_bytes(*total))
                                } else {
                                    updater::format_bytes(*downloaded)
                                };
                                ui.label(egui::RichText::new(prog).font(semibold(13.5)).color(ACCENT));
                            });
                        });
                        ui.add_space(8.0);
                        let bar_w = ui.available_width();
                        let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 8.0), egui::Sense::hover());
                        ui.painter().rect_filled(bar_rect, 4.0, NIGHT_DEEP);
                        let fill = Rect::from_min_size(bar_rect.min, Vec2::new(bar_rect.width() * frac.max(0.02), bar_rect.height()));
                        ui.painter().rect_filled(fill, 4.0, ACCENT);
                        ui.add_space(10.0);
                        let f_can = nav.slot();
                        let c_resp = ui.button("Cancel");
                        if f_can.apply_ring(ui, &c_resp) || c_resp.clicked() {
                            cancel_download = true;
                        }
                    });
                ui.add_space(12.0);
            }
            UpdateState::Installing { info } => {
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.95))
                    .stroke(egui::Stroke::new(1.5, ACCENT.gamma_multiply(0.75)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(20, 15))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 40.0).max(260.0));
                        ui.label(
                            egui::RichText::new(format!("Installing Remaster Havoc {}…", info.tag_name))
                                .font(semibold(16.5))
                                .color(MIST),
                        );
                        ui.label(
                            egui::RichText::new("Verifying archive integrity and replacing executable…")
                                .font(body(13.5))
                                .color(LILAC),
                        );
                    });
                ui.add_space(12.0);
            }
            UpdateState::ReadyToRestart { version, exe_path } if !self.updater.banner_dismissed => {
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.95))
                    .stroke(egui::Stroke::new(1.5, EMERALD.gamma_multiply(0.85)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(20, 15))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 40.0).max(260.0));
                        status_pill(ui, &format!("Updated to v{version}"), EMERALD);
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "Remaster Havoc v{version} is installed and ready. Restart now to launch the updated version."
                            ))
                            .font(body(14.0))
                            .color(MIST),
                        );
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            let f_res = nav.slot();
                            let r_resp = ui.add(
                                egui::Button::new(egui::RichText::new("Restart Now").color(NIGHT).font(semibold(15.5)))
                                    .fill(EMERALD),
                            );
                            if f_res.apply_ring(ui, &r_resp) || r_resp.clicked() {
                                restart_path = Some(exe_path.clone());
                            }
                            let f_lat = nav.slot();
                            let l_resp = ui.button("Later");
                            if f_lat.apply_ring(ui, &l_resp) || l_resp.clicked() {
                                dismiss = true;
                            }
                        });
                    });
                ui.add_space(12.0);
            }
            UpdateState::Failed { message, manual: true, retry_info } if !self.updater.banner_dismissed => {
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.92))
                    .stroke(egui::Stroke::new(1.2, BERRY.gamma_multiply(0.75)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(20, 14))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 40.0).max(260.0));
                        ui.label(egui::RichText::new("Update Check / Install Issue").font(semibold(16.0)).color(BERRY));
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(message).font(body(13.5)).color(LILAC));
                        ui.add_space(10.0);
                        ui.horizontal_wrapped(|ui| {
                            let f_ret = nav.slot();
                            let r_resp = ui.button("Retry");
                            if f_ret.apply_ring(ui, &r_resp) || r_resp.clicked() {
                                if let Some(info) = retry_info {
                                    start_download = Some(info.clone());
                                } else {
                                    retry_check = true;
                                }
                            }
                            let f_gh = nav.slot();
                            let gh_resp = ui.button("Open GitHub Releases");
                            if f_gh.apply_ring(ui, &gh_resp) || gh_resp.clicked() {
                                let url = retry_info
                                    .as_ref()
                                    .map(|i| i.html_url.clone())
                                    .unwrap_or_else(|| updater::RELEASES_PAGE_URL.to_owned());
                                open_url = Some(url);
                            }
                            let f_dis = nav.slot();
                            let d_resp = ui.button("Dismiss");
                            if f_dis.apply_ring(ui, &d_resp) || d_resp.clicked() {
                                dismiss = true;
                            }
                        });
                    });
                ui.add_space(12.0);
            }
            UpdateState::Checking { manual: true } => {
                status_pill(ui, "Checking GitHub for updates…", ACCENT);
                ui.add_space(10.0);
            }
            UpdateState::UpToDate { latest, manual: true } if !self.updater.banner_dismissed => {
                let text = match latest {
                    Some(tag) => format!("Up to date · Remaster Havoc v{} (latest release {tag})", updater::CURRENT_VERSION),
                    None => format!("Up to date · Remaster Havoc v{}", updater::CURRENT_VERSION),
                };
                ui.horizontal(|ui| {
                    status_pill(ui, &text, EMERALD);
                    if ui.add(egui::Button::new(egui::RichText::new("×").color(LILAC)).frame(false)).clicked() {
                        dismiss = true;
                    }
                });
                ui.add_space(10.0);
            }
            _ => {}
        }

        if auto_before != settings.updates.auto_update {
            settings.updates.auto_update = auto_before;
            actions.push(Action::SettingsChanged);
        }
        if let Some(info) = start_download {
            self.updater.start_update(info);
        }
        if cancel_download {
            self.updater.cancel_download();
        }
        if retry_check {
            self.updater.start_check(true);
        }
        if dismiss {
            self.updater.banner_dismissed = true;
        }
        if let Some(url) = open_url {
            open_external_url(&url);
        }
        if let Some(exe) = restart_path {
            actions.push(Action::RestartAfterUpdate(exe));
        }
    }

    fn home_page(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        data: &Result<GameData, String>,
        saves: &SaveBank,
        page_nav: PageNav,
        actions: &mut Vec<Action>,
    ) {
        let count = self.home_item_count.max(1);
        if self.home_focus >= count {
            self.home_focus = count - 1;
        }
        let mut moved = false;
        if self.home_right_focused {
            if page_nav.left {
                if self.home_focus == 0 {
                    self.home_right_focused = false;
                } else {
                    self.home_focus -= 1;
                    moved = true;
                }
            } else if page_nav.right || page_nav.down {
                self.home_focus = (self.home_focus + 1) % count;
                moved = true;
            } else if page_nav.up {
                self.home_focus = (self.home_focus + count - 1) % count;
                moved = true;
            }
        }
        let mut nav = RowNav::new(
            self.home_focus,
            self.home_right_focused && page_nav.show_focus,
            moved,
            self.home_right_focused && page_nav.left,
            self.home_right_focused && page_nav.right,
            self.home_right_focused && page_nav.activate,
        );
        let panel_w = ui.max_rect().width().min(720.0);
        egui::ScrollArea::vertical()
            .id_salt("home_page_scroll")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let inner_w = (panel_w - 8.0).max(280.0);
                ui.set_max_width(inner_w);
                ui.add_space(4.0);
                self.update_banner(ui, settings, inner_w, &mut nav, actions);
                self.home_page_body(ui, settings, data, saves, inner_w, &mut nav, actions);
            });
        self.home_item_count = nav.count.max(1);
        if self.home_focus >= self.home_item_count {
            self.home_focus = self.home_item_count - 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn home_page_body(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        data: &Result<GameData, String>,
        saves: &SaveBank,
        panel_w: f32,
        nav: &mut RowNav,
        actions: &mut Vec<Action>,
    ) {

        match data {
            Ok(_) => {
                status_pill(ui, "Rayman 3 Ready", EMERALD);
                ui.add_space(12.0);

                // Primary hero card: Continue Adventure or Start New Campaign
                let card_stroke = if self.home_right_focused && nav.show_focus() {
                    egui::Stroke::new(2.0, ACCENT.gamma_multiply(0.90))
                } else {
                    egui::Stroke::new(1.5, ACCENT.gamma_multiply(0.45))
                };
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.92))
                    .stroke(card_stroke)
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(24, 22))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 48.0).max(260.0));
                        if let Some(s) = saves.active() {
                            let slot = saves.active_slot;
                            let cont = s.continue_level();
                            let (world_name, stage_title) = r3_sim::campaign::find_stage(&cont)
                                .map(|(_, w, st)| (w.name, st.title))
                                .unwrap_or(("Rayman 3", cont.as_str()));
                            let pct = (s.completion_fraction() * 100.0).round() as u32;
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new(format!("SLOT {}", slot + 1)).font(semibold(12.5)).color(LILAC));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let badge = if s.end_of_game {
                                        ("★ Campaign Complete".to_owned(), EMERALD)
                                    } else {
                                        (format!("{pct}% complete"), ACCENT)
                                    };
                                    ui.label(egui::RichText::new(badge.0).font(semibold(13.5)).color(badge.1));
                                });
                            });
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new(world_name).font(display(32.0)).color(MIST));
                            ui.label(egui::RichText::new(stage_title).font(semibold(16.5)).color(ACCENT));
                            ui.add_space(10.0);

                            // Progress bar
                            let bar_w = ui.available_width();
                            let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, 6.0), egui::Sense::hover());
                            ui.painter().rect_filled(bar_rect, 3.0, NIGHT_DEEP);
                            let frac = s.completion_fraction().max(0.03);
                            let fill = Rect::from_min_size(bar_rect.min, Vec2::new(bar_rect.width() * frac, bar_rect.height()));
                            ui.painter().rect_filled(fill, 3.0, if s.end_of_game { EMERALD } else { ACCENT });
                            ui.add_space(10.0);

                            let age = save::format_saved_age(s.updated_epoch_secs);
                            let age_part = if age.is_empty() { String::new() } else { format!(" · Saved {age}") };
                            ui.label(
                                egui::RichText::new(format!(
                                    "Score {} · Cages {}/{} · Playtime {}{age_part}",
                                    group_digits(s.total_score().max(0) as usize),
                                    s.total_cages(),
                                    r3_sim::campaign::TOTAL_CAMPAIGN_CAGES,
                                    save::format_play_time(s.play_time_secs)
                                ))
                                .font(body(13.5))
                                .color(LILAC),
                            );
                            ui.add_space(16.0);
                            ui.horizontal_wrapped(|ui| {
                                let f_cont = nav.slot();
                                let cont_resp = primary_button(ui, "Continue Campaign");
                                if f_cont.apply_ring(ui, &cont_resp) || cont_resp.clicked() {
                                    actions.push(Action::ContinueCampaign { slot });
                                }
                                if let Some(qs) = saves.quicksave.as_ref() {
                                    let f_qs = nav.slot();
                                    let qs_accent = egui::Color32::from_rgb(132, 228, 255);
                                    let qs_label = format!("Load Last Quicksave · {}", qs.stage_title());
                                    let qs_resp = ui
                                        .add(
                                            egui::Button::new(
                                                egui::RichText::new(qs_label).font(semibold(15.5)).color(qs_accent),
                                            )
                                            .fill(NIGHT_DEEP)
                                            .stroke(egui::Stroke::new(1.4, qs_accent.gamma_multiply(0.75)))
                                            .corner_radius(8.0)
                                            .min_size(egui::vec2(0.0, 38.0)),
                                        )
                                        .on_hover_text(format!(
                                            "Resume exact spot in {} · Saved {}",
                                            qs.world_and_stage(),
                                            qs.time_label()
                                        ));
                                    if f_qs.apply_ring(ui, &qs_resp) || qs_resp.clicked() {
                                        actions.push(Action::LoadQuicksave);
                                    }
                                }
                                let f_slots = nav.slot();
                                let slots_resp = ui.button("Save Slots & Chapters");
                                if f_slots.apply_ring(ui, &slots_resp) || slots_resp.clicked() {
                                    self.home_right_focused = false;
                                    self.play_focus = 0;
                                    self.page = Page::Play;
                                }
                            });
                            if let Some(qs) = saves.quicksave.as_ref() {
                                ui.add_space(8.0);
                                let qs_accent = egui::Color32::from_rgb(132, 228, 255);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Last Quicksave (F9): {} · {}",
                                        qs.world_and_stage(),
                                        qs.time_label()
                                    ))
                                    .font(body(13.0))
                                    .color(qs_accent.gamma_multiply(0.90)),
                                );
                            }
                        } else {
                            ui.label(egui::RichText::new("Begin Your Adventure").font(display(32.0)).color(MIST));
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new(
                                    "Play Rayman 3: Hoodlum Havoc natively in modern widescreen with real-time lighting, \
                                     modern materials, 3D audio, and full controller or keyboard and mouse support.",
                                )
                                .font(body(14.5))
                                .color(LILAC),
                            );
                            ui.add_space(16.0);
                            ui.horizontal_wrapped(|ui| {
                                let f_new = nav.slot();
                                let new_resp = primary_button(ui, "Start New Campaign");
                                if f_new.apply_ring(ui, &new_resp) || new_resp.clicked() {
                                    actions.push(Action::NewCampaign { slot: saves.active_slot });
                                }
                                if let Some(qs) = saves.quicksave.as_ref() {
                                    let f_qs = nav.slot();
                                    let qs_accent = egui::Color32::from_rgb(132, 228, 255);
                                    let qs_label = format!("Load Last Quicksave · {}", qs.stage_title());
                                    let qs_resp = ui.add(
                                        egui::Button::new(
                                            egui::RichText::new(qs_label).font(semibold(15.5)).color(qs_accent),
                                        )
                                        .fill(NIGHT_DEEP)
                                        .stroke(egui::Stroke::new(1.4, qs_accent.gamma_multiply(0.75)))
                                        .corner_radius(8.0)
                                        .min_size(egui::vec2(0.0, 38.0)),
                                    );
                                    if f_qs.apply_ring(ui, &qs_resp) || qs_resp.clicked() {
                                        actions.push(Action::LoadQuicksave);
                                    }
                                }
                                let f_slots = nav.slot();
                                let slots_resp = ui.button("Choose Save Slot");
                                if f_slots.apply_ring(ui, &slots_resp) || slots_resp.clicked() {
                                    self.home_right_focused = false;
                                    self.play_focus = 0;
                                    self.page = Page::Play;
                                }
                            });
                            if let Some(qs) = saves.quicksave.as_ref() {
                                ui.add_space(8.0);
                                let qs_accent = egui::Color32::from_rgb(132, 228, 255);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Last Quicksave (F9): {} · {}",
                                        qs.world_and_stage(),
                                        qs.time_label()
                                    ))
                                    .font(body(13.0))
                                    .color(qs_accent.gamma_multiply(0.90)),
                                );
                            }
                        }
                    });

                ui.add_space(12.0);
                // Quick tips strip
                egui::Frame::NONE
                    .fill(NIGHT_DEEP.gamma_multiply(0.65))
                    .stroke(egui::Stroke::new(1.0, DUSK))
                    .corner_radius(12.0)
                    .inner_margin(egui::Margin::symmetric(18, 12))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 36.0).max(260.0));
                        ui.spacing_mut().item_spacing.y = 6.0;
                        for (key, desc) in [
                            ("F1 / D-Pad →", "Switch between Remastered and Classic 2003 graphics anytime in-game"),
                            ("F2 / Select", "Open Photo Mode with free camera, Depth of Field, and custom sun angle"),
                            ("F5 / F9", "Quicksave & Quickload your exact spot while grounded on foot"),
                            ("Esc / Start", "Pause menu with live Settings, Controls, and Cheats"),
                        ] {
                            ui.horizontal(|ui| {
                                egui::Frame::NONE
                                    .fill(DUSK)
                                    .corner_radius(6.0)
                                    .inner_margin(egui::Margin::symmetric(8, 2))
                                    .show(ui, |ui| {
                                        ui.label(egui::RichText::new(key).font(semibold(12.5)).color(ACCENT));
                                    });
                                ui.label(egui::RichText::new(desc).font(body(13.5)).color(LILAC));
                            });
                        }
                    });
            }
            Err(e) => {
                status_pill(ui, "Rayman 3 Installation Required", BERRY);
                ui.add_space(16.0);
                egui::Frame::NONE
                    .fill(DUSK.gamma_multiply(0.92))
                    .stroke(egui::Stroke::new(1.5, BERRY.gamma_multiply(0.65)))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(24, 22))
                    .show(ui, |ui| {
                        ui.set_width((panel_w - 48.0).max(260.0));
                        ui.label(egui::RichText::new("Locate Your Rayman 3 Folder").font(display(30.0)).color(MIST));
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(
                                "Remaster Havoc requires a pre-installed copy of Rayman 3: Hoodlum Havoc \
                                 (GOG, Ubisoft Connect, Steam, or Retail). Original game files are read-only and never modified.",
                            )
                            .font(body(14.5))
                            .color(LILAC),
                        );
                        ui.add_space(10.0);
                        ui.label(egui::RichText::new(e).font(body(13.5)).color(BERRY));
                        if let Some(note) = &self.browse_note {
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new(note).font(body(13.0)).color(ACCENT));
                        }
                        ui.add_space(16.0);
                        ui.horizontal_wrapped(|ui| {
                            let picking = self.browse_rx.is_some();
                            let f_br = nav.slot();
                            let br_resp = ui.add_enabled(
                                !picking,
                                egui::Button::new(
                                    egui::RichText::new(if picking { "Waiting for dialog…" } else { "Browse for Game Folder…" })
                                        .color(NIGHT)
                                        .font(semibold(15.5)),
                                )
                                .fill(ACCENT),
                            );
                            if (f_br.apply_ring(ui, &br_resp) && !picking) || br_resp.clicked() {
                                self.start_folder_browse(BrowseTarget::GameFolder, "Select your Rayman 3 installation folder", None);
                            }
                            let f_ad = nav.slot();
                            let ad_resp = ui.button("Auto-Detect");
                            if f_ad.apply_ring(ui, &ad_resp) || ad_resp.clicked() {
                                if let Some(found) = r3_data::install::guess() {
                                    self.folder_edit = found.display().to_string();
                                    settings.game_dir = Some(found);
                                }
                                actions.push(Action::ReloadData);
                            }
                            let f_fs = nav.slot();
                            let fs_resp = ui.button("Folder Settings");
                            if f_fs.apply_ring(ui, &fs_resp) || fs_resp.clicked() {
                                self.home_right_focused = false;
                                self.options_tab = 3;
                                self.options_focus = 0;
                                self.page = Page::Options;
                            }
                        });
                    });
            }
        }
    }

    fn extras_page(&mut self, ui: &mut egui::Ui, data: &Result<GameData, String>, assets: &Arc<Assets>, page_nav: PageNav) {
        if page_nav.down {
            self.extras_focus = (self.extras_focus + 1) % 3;
        }
        if page_nav.up {
            self.extras_focus = (self.extras_focus + 2) % 3;
        }
        let panel_w = ui.max_rect().width().min(760.0);
        ui.set_max_width(panel_w);
        ui.add_space(4.0);
        ui.label(egui::RichText::new("Extras & Modding").font(display(38.0)).color(MIST));
        ui.label(
            egui::RichText::new("Explore any level freely, customize textures, or swap UI and in-game fonts.")
                .font(body(14.5))
                .color(LILAC),
        );
        ui.add_space(16.0);

        let ready = data.is_ok();
        let cards: [(&str, &str, &str, bool, Page); 3] = [
            (
                "Level Explorer",
                "Browse all 61 stages, inspect their scene graphs, or jump into 3D free camera and sandbox play without touching campaign saves.",
                "Open Explorer",
                ready,
                Page::Levels,
            ),
            (
                "Texture Studio",
                "Inspect original and reworked textures side by side, export PNG templates, and preview custom texture packs live.",
                "Open Studio",
                ready,
                Page::Textures,
            ),
            (
                "Custom Fonts",
                "Preview every text role and drop TrueType or OpenType files into your rework folder to customize typography.",
                "View Fonts",
                true,
                Page::Fonts,
            ),
        ];

        for (idx, (title, desc, btn, enabled, dest)) in cards.into_iter().enumerate() {
            let focused = page_nav.show_focus && self.extras_focus == idx;
            egui::Frame::NONE
                .fill(if focused { DUSK_HI.gamma_multiply(0.92) } else { DUSK.gamma_multiply(0.9) })
                .stroke(egui::Stroke::new(if focused { 2.0 } else { 1.0 }, if focused { ACCENT } else { DUSK_HI }))
                .corner_radius(12.0)
                .inner_margin(egui::Margin::symmetric(20, 16))
                .show(ui, |ui| {
                    ui.set_width((panel_w - 40.0).max(260.0));
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.set_max_width((panel_w - 200.0).max(180.0));
                            ui.label(egui::RichText::new(title).font(semibold(19.0)).color(MIST));
                            ui.add_space(3.0);
                            ui.label(egui::RichText::new(desc).font(body(13.5)).color(LILAC));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let resp = ui.add_enabled(
                                enabled,
                                egui::Button::new(
                                    egui::RichText::new(btn)
                                        .font(semibold(14.5))
                                        .color(if enabled { NIGHT } else { LILAC }),
                                )
                                .fill(if enabled { ACCENT } else { NIGHT_DEEP })
                                .stroke(if focused && enabled { egui::Stroke::new(2.0, MIST) } else { egui::Stroke::NONE })
                                .min_size(egui::vec2(126.0, 34.0)),
                            );
                            if resp.hovered() {
                                self.extras_focus = idx;
                            }
                            if resp.clicked() || (page_nav.activate && self.extras_focus == idx && enabled) {
                                if let Ok(d) = data {
                                    match dest {
                                        Page::Textures => {
                                            self.textures.get_or_insert_with(|| textures::TextureViewer::new(d, assets.clone()));
                                        }
                                        Page::Levels => {
                                            self.levels.get_or_insert_with(|| levels::LevelBrowser::new(d));
                                        }
                                        _ => {}
                                    }
                                }
                                self.page = dest;
                            }
                        });
                    });
                });
            ui.add_space(12.0);
        }
        if !ready {
            ui.label(
                egui::RichText::new("Locate your Rayman 3 installation in Options → Data & Updates to unlock Level Explorer and Texture Studio.")
                    .font(body(13.5))
                    .color(BERRY),
            );
        }
    }

    fn fonts_page(&mut self, ui: &mut egui::Ui, assets: &Assets) {
        let dir = assets.rework.fonts_dir();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Custom Fonts").font(display(36.0)).color(MIST));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Back to Extras").clicked() {
                    self.page = Page::Extras;
                }
            });
        });
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Drop a TrueType (.ttf) or OpenType (.otf) file named after any role into the fonts folder to replace it live.",
            )
            .font(body(14.0))
            .color(LILAC),
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Open Fonts Folder").clicked() {
                if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| textures::open_path(&dir)) {
                    log::warn!("could not open {}: {e}", dir.display());
                }
            }
            ui.add(egui::Label::new(egui::RichText::new(textures::pretty_path(&dir)).color(LILAC).font(body(13.5))).truncate());
        });
        for e in &assets.fonts.errors {
            ui.colored_label(BERRY, format!("Could not load font (using built-in): {e}"));
        }
        ui.add_space(10.0);
        egui::ScrollArea::vertical().id_salt("fonts").auto_shrink([false, false]).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            for role in Role::ALL {
                let font = assets.fonts.get(role);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(role.label()).font(semibold(17.0)));
                    let (source, color) = match &font.source {
                        Source::BuiltIn(name) => {
                            (format!("{name} (built-in) · fonts/{}.ttf or .otf", role.key()), LILAC)
                        }
                        Source::File(path) => (format!("fonts/{}", path.file_name().unwrap_or_default().to_string_lossy()), ACCENT),
                    };
                    ui.add(egui::Label::new(egui::RichText::new(source).color(color).font(body(13.5))).truncate());
                });
                ui.label(egui::RichText::new(role.about()).color(LILAC).font(body(13.5)));
                ui.add(egui::Label::new(egui::RichText::new(role.sample()).font(role_font(role, 24.0))).truncate());
                ui.add_space(12.0);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn options(
        &mut self,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        data: &Result<GameData, String>,
        dlss_available: bool,
        pad: GamepadFrame,
        page_nav: PageNav,
        controller_name: Option<&str>,
    ) -> Option<Action> {
        let mut action = None;
        let panel_w = ui.max_rect().width().min(820.0);
        ui.set_max_width(panel_w);
        ui.add_space(4.0);

        let pad_kind = pad.kind;
        let count = self.options_item_count.max(1);
        if self.options_focus >= count {
            self.options_focus = count - 1;
        }
        let mut moved = false;
        if self.rebinding_action.is_none() {
            if page_nav.down {
                self.options_focus = (self.options_focus + 1) % count;
                moved = true;
            }
            if page_nav.up {
                self.options_focus = (self.options_focus + count - 1) % count;
                moved = true;
            }
        }
        let mut nav = RowNav::new(
            self.options_focus,
            page_nav.show_focus && self.rebinding_action.is_none(),
            moved,
            self.rebinding_action.is_none() && page_nav.left,
            self.rebinding_action.is_none() && page_nav.right,
            self.rebinding_action.is_none() && page_nav.activate,
        );

        ui.horizontal(|ui| {
            if pad.connected {
                let lb = match pad_kind {
                    ControllerKind::PlayStation => "L1",
                    ControllerKind::Nintendo => "L",
                    _ => "LB",
                };
                bumper_badge(ui, lb);
                ui.add_space(6.0);
            }
            for (i, name) in ["Display", "Audio", "Controls", "Data & Updates"].iter().enumerate() {
                let sel = self.options_tab == i;
                let text = egui::RichText::new(*name).font(display(28.0)).color(if sel { MIST } else { LILAC });
                let resp = ui.add(egui::Button::new(text).frame(false));
                if sel {
                    let r = resp.rect;
                    ui.painter().rect_filled(
                        Rect::from_min_max(Pos2::new(r.min.x + 2.0, r.max.y), Pos2::new(r.max.x - 2.0, r.max.y + 3.0)),
                        2.0,
                        ACCENT,
                    );
                }
                if resp.clicked() {
                    self.options_tab = i;
                    self.options_focus = 0;
                }
                ui.add_space(12.0);
            }
            if pad.connected {
                let rb = match pad_kind {
                    ControllerKind::PlayStation => "R1",
                    ControllerKind::Nintendo => "R",
                    _ => "RB",
                };
                bumper_badge(ui, rb);
            }
        });
        ui.add_space(14.0);

        let before = settings.clone();
        match self.options_tab {
            0 => {
                egui::ScrollArea::vertical()
                    .id_salt("options_display_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let row_w = (panel_w - 16.0).max(320.0);
                        ui.set_width(row_w);
                        let lang_note = format!("Subtitles, menus, and spoken voices ({}).", settings.language.label());
                        let f = nav.slot();
                        let langs = [
                            ("EN", crate::settings::Language::English),
                            ("FR", crate::settings::Language::French),
                            ("ES", crate::settings::Language::Spanish),
                            ("IT", crate::settings::Language::Italian),
                            ("DE", crate::settings::Language::German),
                        ];
                        if let Some(d) = f.cycle_delta() {
                            let vals = langs.map(|(_, v)| v);
                            cycle_option(&mut settings.language, &vals, d);
                        }
                        setting_row(ui, row_w, "Language", &lang_note, f, |ui| {
                            segmented(ui, &mut settings.language, &langs);
                        });

                        let f = nav.slot();
                        if f.toggled() {
                            settings.display.fullscreen = !settings.display.fullscreen;
                        }
                        setting_row(ui, row_w, "Fullscreen", "Borderless fullscreen at your desktop resolution.", f, |ui| {
                            toggle(ui, &mut settings.display.fullscreen);
                        });

                        let f = nav.slot();
                        if f.toggled() {
                            settings.display.vsync = !settings.display.vsync;
                        }
                        setting_row(ui, row_w, "Vertical sync", "Match frame rate to your display to prevent tearing.", f, |ui| {
                            toggle(ui, &mut settings.display.vsync);
                        });

                        let fps_enabled = !settings.display.vsync;
                        let f = if fps_enabled { nav.slot() } else { SlotFocus::disabled() };
                        let fps_opts = [
                            ("Off", FpsCap::Off),
                            ("60", FpsCap::Fps60),
                            ("120", FpsCap::Fps120),
                            ("144", FpsCap::Fps144),
                            ("240", FpsCap::Fps240),
                        ];
                        if let Some(d) = f.cycle_delta() {
                            let vals = fps_opts.map(|(_, v)| v);
                            cycle_option(&mut settings.display.fps_cap, &vals, d);
                        }
                        ui.add_enabled_ui(fps_enabled, |ui| {
                            setting_row(
                                ui,
                                row_w,
                                "FPS limit",
                                "Frame-rate cap when VSync is off (Main Menu caps at 120).",
                                f,
                                |ui| {
                                    segmented(ui, &mut settings.display.fps_cap, &fps_opts);
                                },
                            );
                        });

                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.display.fov_deg, d * 5.0, 50.0, 105.0);
                        }
                        setting_row(ui, row_w, "Field of view", "Gameplay vertical camera FOV (default 65°).", f, |ui| {
                            ui.add(egui::Slider::new(&mut settings.display.fov_deg, 50.0..=105.0).show_value(false));
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new(format!("{:>3}°", settings.display.fov_deg.round() as i32))
                                    .font(semibold(13.5))
                                    .color(LILAC),
                            );
                        });

                        let f = nav.slot();
                        if f.toggled() {
                            settings.display.show_fps = !settings.display.show_fps;
                        }
                        setting_row(ui, row_w, "Framerate counter", "Show FPS and frame time in the top-right (F3).", f, |ui| {
                            toggle(ui, &mut settings.display.show_fps);
                        });

                        let dlss_note = if dlss_available {
                            "AI upscaling and DLAA anti-aliasing. Off uses 4× MSAA."
                        } else {
                            "Not supported on this GPU — using native 4× MSAA."
                        };
                        let dlss_enabled = dlss_available && !settings.display.classic_graphics;
                        let f = if dlss_enabled { nav.slot() } else { SlotFocus::disabled() };
                        let dlss_opts = [
                            ("Off", DlssMode::Off),
                            ("DLAA", DlssMode::Dlaa),
                            ("Quality", DlssMode::Quality),
                            ("Bal", DlssMode::Balanced),
                            ("Perf", DlssMode::Performance),
                            ("Ultra", DlssMode::UltraPerformance),
                        ];
                        if let Some(d) = f.cycle_delta() {
                            let vals = dlss_opts.map(|(_, v)| v);
                            cycle_option(&mut settings.display.dlss, &vals, d);
                        }
                        ui.add_enabled_ui(dlss_enabled, |ui| {
                            setting_row(ui, row_w, "NVIDIA DLSS", dlss_note, f, |ui| {
                                segmented(ui, &mut settings.display.dlss, &dlss_opts);
                            });
                        });

                        let dlss_using = dlss_available && !settings.display.classic_graphics && settings.display.dlss.is_enabled();
                        let rs_enabled = !dlss_using;
                        let f = if rs_enabled { nav.slot() } else { SlotFocus::disabled() };
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.display.render_scale, d * 0.05, 0.50, 1.00);
                        }
                        ui.add_enabled_ui(rs_enabled, |ui| {
                            slider_setting_row(
                                ui,
                                row_w,
                                "Render scale",
                                "Internal 3D resolution when DLSS is off (lower boosts FPS).",
                                &mut settings.display.render_scale,
                                0.50..=1.00,
                                f,
                            );
                        });

                        let f = nav.slot();
                        let mut size = MENU_SIZES
                            .iter()
                            .map(|(_, v)| *v)
                            .min_by(|a, b| (a - settings.display.ui_scale).abs().total_cmp(&(b - settings.display.ui_scale).abs()))
                            .unwrap_or(1.0);
                        if let Some(d) = f.cycle_delta() {
                            let vals = MENU_SIZES.map(|(_, v)| v);
                            if cycle_option(&mut size, &vals, d) {
                                settings.display.ui_scale = size;
                            }
                        }
                        setting_row(ui, row_w, "Interface scale", "Overall size of menus and text.", f, |ui| {
                            if segmented(ui, &mut size, &MENU_SIZES).changed() {
                                settings.display.ui_scale = size;
                            }
                        });

                        let f = nav.slot();
                        if f.toggled() {
                            settings.display.classic_graphics = !settings.display.classic_graphics;
                        }
                        setting_row(
                            ui,
                            row_w,
                            "Classic 2003 graphics",
                            "Authentic 2003 rendering. Toggle anytime in-game with F1.",
                            f,
                            |ui| {
                                toggle(ui, &mut settings.display.classic_graphics);
                            },
                        );

                        let modern_enabled = !settings.display.classic_graphics;
                        ui.add_enabled_ui(modern_enabled, |ui| {
                            let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                            let q_opts = [
                                ("Low", GraphicsQuality::Low),
                                ("Med", GraphicsQuality::Medium),
                                ("High", GraphicsQuality::High),
                                ("Ultra", GraphicsQuality::Ultra),
                            ];
                            let mut q = settings.display.quality;
                            if let Some(d) = f.cycle_delta() {
                                let vals = q_opts.map(|(_, v)| v);
                                if cycle_option(&mut q, &vals, d) {
                                    q.apply_to(&mut settings.display);
                                }
                            }
                            setting_row(
                                ui,
                                row_w,
                                "Graphics quality",
                                "Scales AO, reflections, god rays, foliage density, and shadows.",
                                f,
                                |ui| {
                                    if segmented(ui, &mut q, &q_opts).changed() {
                                        q.apply_to(&mut settings.display);
                                    }
                                },
                            );

                            let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                            if f.toggled() {
                                settings.display.modern_materials = !settings.display.modern_materials;
                            }
                            setting_row(
                                ui,
                                row_w,
                                "Remastered materials",
                                "Refractive water, wind-swept foliage, cloth, parallax depth, and PBR surfaces.",
                                f,
                                |ui| {
                                    toggle(ui, &mut settings.display.modern_materials);
                                },
                            );

                            let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                            if f.toggled() {
                                settings.display.character_shadows = !settings.display.character_shadows;
                            }
                            setting_row(ui, row_w, "Character shadows", "Soft real-time shadows cast by characters.", f, |ui| {
                                toggle(ui, &mut settings.display.character_shadows);
                            });

                            let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                            if f.toggled() {
                                settings.display.dynamic_lights = !settings.display.dynamic_lights;
                            }
                            setting_row(
                                ui,
                                row_w,
                                "Dynamic level lighting",
                                "Real-time per-pixel lighting from torches, lamps, and glows.",
                                f,
                                |ui| {
                                    toggle(ui, &mut settings.display.dynamic_lights);
                                },
                            );

                            if settings.display.dynamic_lights {
                                let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                                let ls_opts = [("Off", LightShadows::Off), ("Few", LightShadows::Few), ("Many", LightShadows::Many)];
                                if let Some(d) = f.cycle_delta() {
                                    let vals = ls_opts.map(|(_, v)| v);
                                    cycle_option(&mut settings.display.light_shadows, &vals, d);
                                }
                                setting_row(ui, row_w, "Light shadows", "How many nearby lights cast real-time shadows.", f, |ui| {
                                    segmented(ui, &mut settings.display.light_shadows, &ls_opts);
                                });
                            }

                            let f = if modern_enabled { nav.slot() } else { SlotFocus::disabled() };
                            if f.toggled() {
                                settings.display.ambient_ripples = !settings.display.ambient_ripples;
                            }
                            setting_row(ui, row_w, "Water ripples", "Gentle ambient ripples across modern water surfaces.", f, |ui| {
                                toggle(ui, &mut settings.display.ambient_ripples);
                            });
                        });
                    });
            }
            1 => {
                egui::ScrollArea::vertical()
                    .id_salt("options_audio_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let row_w = (panel_w - 16.0).max(320.0);
                        ui.set_width(row_w);
                        let f = nav.slot();
                        if f.toggled() {
                            settings.audio.muted = !settings.audio.muted;
                        }
                        setting_row(ui, row_w, "Mute all", "Silence music, voices, and sound effects.", f, |ui| {
                            toggle(ui, &mut settings.audio.muted);
                        });
                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.audio.master, d * 0.05, 0.0, 1.0);
                        }
                        slider_setting_row(ui, row_w, "Master volume", "Overall loudness.", &mut settings.audio.master, 0.0..=1.0, f);

                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.audio.music, d * 0.05, 0.0, 1.0);
                        }
                        slider_setting_row(ui, row_w, "Music & ambiance", "Background music and level atmosphere.", &mut settings.audio.music, 0.0..=1.0, f);

                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.audio.sfx, d * 0.05, 0.0, 1.0);
                        }
                        slider_setting_row(ui, row_w, "Sound effects", "Footsteps, punches, jumps, and impacts.", &mut settings.audio.sfx, 0.0..=1.0, f);

                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.audio.voice, d * 0.05, 0.0, 1.0);
                        }
                        slider_setting_row(ui, row_w, "Voices", "Character dialogue and Murfy's tips.", &mut settings.audio.voice, 0.0..=1.0, f);
                    });
            }
            2 => {
                egui::ScrollArea::vertical()
                    .id_salt("options_controls_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let row_w = (panel_w - 16.0).max(320.0);
                        ui.set_width(row_w);
                        let detected_kind = controller_name
                            .map(ControllerKind::from_name)
                            .filter(|&k| k != ControllerKind::Generic)
                            .unwrap_or(pad_kind);
                        if controller_name.is_some() {
                            let layout_label = match detected_kind {
                                ControllerKind::PlayStation => "Controller connected · PlayStation prompts",
                                ControllerKind::Xbox => "Controller connected · Xbox prompts",
                                ControllerKind::Nintendo => "Controller connected · Nintendo prompts",
                                ControllerKind::Generic => "Controller connected",
                            };
                            status_pill(ui, layout_label, EMERALD);
                        } else {
                            status_pill(ui, "No controller detected — plug in USB or Bluetooth anytime", LILAC);
                        }
                        ui.add_space(10.0);

                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.mouse.sensitivity, d * 0.10, 0.2, 3.0);
                        }
                        slider_setting_row(
                            ui,
                            row_w,
                            "Mouse sensitivity",
                            "Orbit camera, Look Mode, and Shock Rocket mouse speed.",
                            &mut settings.mouse.sensitivity,
                            0.2..=3.0,
                            f,
                        );
                        let f = nav.slot();
                        if f.toggled() {
                            settings.mouse.invert_y = !settings.mouse.invert_y;
                        }
                        setting_row(ui, row_w, "Invert mouse Y", "Invert vertical mouse look and Shock Rocket pitch.", f, |ui| {
                            toggle(ui, &mut settings.mouse.invert_y);
                        });
                        let f = nav.slot();
                        if f.toggled() {
                            settings.mouse.invert_x = !settings.mouse.invert_x;
                        }
                        setting_row(ui, row_w, "Invert mouse X", "Invert horizontal mouse camera orbit.", f, |ui| {
                            toggle(ui, &mut settings.mouse.invert_x);
                        });
                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.controller.camera_sensitivity, d * 0.10, 0.4, 2.2);
                        }
                        slider_setting_row(
                            ui,
                            row_w,
                            "Controller look speed",
                            "Right Stick orbit, Look Mode, and Shock Rocket steering.",
                            &mut settings.controller.camera_sensitivity,
                            0.4..=2.2,
                            f,
                        );
                        let f = nav.slot();
                        if f.toggled() {
                            settings.controller.invert_y = !settings.controller.invert_y;
                        }
                        setting_row(ui, row_w, "Invert controller Y", "Invert vertical Right Stick pitch.", f, |ui| {
                            toggle(ui, &mut settings.controller.invert_y);
                        });
                        let f = nav.slot();
                        if let Some(d) = f.slider_delta() {
                            step_f32(&mut settings.controller.deadzone, d * 0.02, 0.05, 0.35);
                        }
                        slider_setting_row(
                            ui,
                            row_w,
                            "Stick deadzone",
                            "Radial deadzone for Left and Right Sticks.",
                            &mut settings.controller.deadzone,
                            0.05..=0.35,
                            f,
                        );
                        let f = nav.slot();
                        if f.toggled() {
                            settings.controller.rumble = !settings.controller.rumble;
                        }
                        setting_row(
                            ui,
                            row_w,
                            "Controller rumble",
                            "Dual-motor haptics for punches, hits, landings, and boosts.",
                            f,
                            |ui| {
                                toggle(ui, &mut settings.controller.rumble);
                            },
                        );
                        if settings.controller.rumble {
                            let f = nav.slot();
                            if let Some(d) = f.slider_delta() {
                                step_f32(&mut settings.controller.rumble_strength, d * 0.05, 0.0, 1.0);
                            }
                            slider_setting_row(
                                ui,
                                row_w,
                                "Rumble strength",
                                "Overall controller vibration intensity.",
                                &mut settings.controller.rumble_strength,
                                0.0..=1.0,
                                f,
                            );
                        }

                        ui.add_space(14.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Keyboard Bindings").font(semibold(17.5)).color(MIST));
                            ui.add_space(10.0);
                            let f_wasd = nav.slot();
                            nav.horizontal_step(f_wasd, false, true);
                            let r_wasd = ui.button("WASD");
                            if f_wasd.apply_ring(ui, &r_wasd) || r_wasd.clicked() {
                                settings.keybinds = KeyBindings::wasd();
                                self.rebinding_action = None;
                            }
                            let f_az = nav.slot();
                            nav.horizontal_step(f_az, true, true);
                            let r_az = ui.button("ZQSD (AZERTY)");
                            if f_az.apply_ring(ui, &r_az) || r_az.clicked() {
                                settings.keybinds = KeyBindings::azerty();
                                self.rebinding_action = None;
                            }
                            let f_def = nav.slot();
                            nav.horizontal_step(f_def, true, false);
                            let r_def = ui.button("Reset Defaults");
                            if f_def.apply_ring(ui, &r_def) || r_def.clicked() {
                                settings.keybinds = KeyBindings::default();
                                self.rebinding_action = None;
                            }
                        });
                        ui.label(
                            egui::RichText::new("Click any binding to reassign it (Arrow keys also work for movement).")
                                .font(body(13.0))
                                .color(LILAC),
                        );
                        ui.add_space(6.0);

                        for act in BindAction::ALL {
                            let f = nav.slot();
                            let listening = self.rebinding_action == Some(act);
                            let key_text = if listening {
                                "Press a key… (Esc cancel)".to_owned()
                            } else {
                                format!("{}{}", act.get(&settings.keybinds).label(), act.mouse_note())
                            };
                            let row = Rect::from_min_size(ui.cursor().min, Vec2::new(row_w, 36.0));
                            f.paint_row_bg(ui, row);
                            ui.painter().line_segment(
                                [Pos2::new(row.min.x, row.max.y), Pos2::new(row.max.x, row.max.y)],
                                egui::Stroke::new(1.0, DUSK.gamma_multiply(0.75)),
                            );
                            let split = row.min.x + row.width() * 0.52;
                            ui.scope_builder(
                                egui::UiBuilder::new()
                                    .max_rect(Rect::from_min_max(row.min + Vec2::new(8.0, 0.0), Pos2::new(split - 8.0, row.max.y)))
                                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
                                |ui| {
                                    ui.label(egui::RichText::new(act.label()).font(body(14.0)).color(if f.highlight { ACCENT } else { MIST }));
                                },
                            );
                            ui.scope_builder(
                                egui::UiBuilder::new()
                                    .max_rect(Rect::from_min_max(Pos2::new(split, row.min.y), row.max))
                                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
                                |ui| {
                                    let btn = egui::Button::new(
                                        egui::RichText::new(key_text)
                                            .font(semibold(13.0))
                                            .color(if listening { NIGHT } else { ACCENT }),
                                    )
                                    .fill(if listening { ACCENT } else { NIGHT_DEEP })
                                    .stroke(egui::Stroke::new(if f.highlight { 2.0 } else { 1.0 }, if listening || f.highlight { ACCENT } else { DUSK }))
                                    .corner_radius(6.0)
                                    .min_size(egui::vec2(160.0, 26.0));
                                    if ui.add(btn).clicked() || f.activate {
                                        self.rebinding_action = if listening { None } else { Some(act) };
                                    }
                                },
                            );
                            ui.advance_cursor_after_rect(row);
                        }

                        ui.add_space(12.0);
                        ui.label(egui::RichText::new("Controller & System Shortcuts").font(semibold(15.5)).color(MIST));
                        ui.add_space(4.0);
                        let ps = detected_kind == ControllerKind::PlayStation;
                        let binds: [(&str, &str, &str); 9] = if ps {
                            [
                                ("Camera & Distance", "R-Stick · R3 recenter · D-Pad ↑↓", "Mouse · Scroll zoom"),
                                ("Jump / Shoot / Grimace", "Cross / Square / Circle", "Custom keys"),
                                ("Strafe / Crouch / Look", "R1·R2 / L1·L2 / Triangle", "Custom keys"),
                                ("Rocket Boost", "Hold Square in flight", "Hold Left Click"),
                                ("Free Camera", "D-Pad ←", "P"),
                                ("Classic / Remastered", "D-Pad →", "F1"),
                                ("Skip Cutscene", "Cross", "Enter / Tab"),
                                ("Photo Mode", "Create / Select", "F2"),
                                ("Pause Menu", "Options / Start", "Esc"),
                            ]
                        } else {
                            [
                                ("Camera & Distance", "R-Stick · R3 recenter · D-Pad ↑↓", "Mouse · Scroll zoom"),
                                ("Jump / Shoot / Grimace", "A / X / B", "Custom keys"),
                                ("Strafe / Crouch / Look", "RB·RT / LB·LT / Y", "Custom keys"),
                                ("Rocket Boost", "Hold X in flight", "Hold Left Click"),
                                ("Free Camera", "D-Pad ←", "P"),
                                ("Classic / Remastered", "D-Pad →", "F1"),
                                ("Skip Cutscene", "A / Cross", "Enter / Tab"),
                                ("Photo Mode", "View / Select", "F2"),
                                ("Pause Menu", "Menu / Start", "Esc"),
                            ]
                        };
                        for (label, pad_bind, kb_bind) in binds {
                            let row = Rect::from_min_size(ui.cursor().min, Vec2::new(row_w, 32.0));
                            ui.painter().line_segment(
                                [Pos2::new(row.min.x, row.max.y), Pos2::new(row.max.x, row.max.y)],
                                egui::Stroke::new(1.0, DUSK.gamma_multiply(0.65)),
                            );
                            let c1 = row.min.x + row.width() * 0.36;
                            let c2 = row.min.x + row.width() * 0.70;
                            ui.scope_builder(
                                egui::UiBuilder::new()
                                    .max_rect(Rect::from_min_max(row.min, Pos2::new(c1 - 8.0, row.max.y)))
                                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
                                |ui| {
                                    ui.label(egui::RichText::new(label).font(body(13.5)).color(MIST));
                                },
                            );
                            ui.scope_builder(
                                egui::UiBuilder::new()
                                    .max_rect(Rect::from_min_max(Pos2::new(c1, row.min.y), Pos2::new(c2 - 8.0, row.max.y)))
                                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
                                |ui| {
                                    if pad_bind == "—" {
                                        ui.label(egui::RichText::new("—").font(body(13.0)).color(LILAC.gamma_multiply(0.5)));
                                    } else {
                                        egui::Frame::NONE
                                            .fill(DUSK)
                                            .corner_radius(6.0)
                                            .inner_margin(egui::Margin::symmetric(8, 2))
                                            .show(ui, |ui| {
                                                ui.label(egui::RichText::new(pad_bind).font(semibold(12.5)).color(ACCENT));
                                            });
                                    }
                                },
                            );
                            ui.scope_builder(
                                egui::UiBuilder::new()
                                    .max_rect(Rect::from_min_max(Pos2::new(c2, row.min.y), row.max))
                                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
                                |ui| {
                                    egui::Frame::NONE
                                        .fill(NIGHT_DEEP)
                                        .stroke(egui::Stroke::new(1.0, DUSK))
                                        .corner_radius(6.0)
                                        .inner_margin(egui::Margin::symmetric(8, 2))
                                        .show(ui, |ui| {
                                            ui.label(egui::RichText::new(kb_bind).font(semibold(12.5)).color(LILAC));
                                        });
                                },
                            );
                            ui.advance_cursor_after_rect(row);
                        }
                    });
            }
            _ => {
                egui::ScrollArea::vertical()
                    .id_salt("options_folder_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let row_w = (panel_w - 16.0).max(320.0);
                        ui.set_width(row_w);

                        match data {
                            Ok(d) => status_pill(
                                ui,
                                &format!(
                                    "Verified Rayman 3 installation · {} levels · {} textures",
                                    d.levels.len(),
                                    group_digits(d.texture_count())
                                ),
                                EMERALD,
                            ),
                            Err(_) => status_pill(ui, "Rayman 3 installation required", BERRY),
                        }
                        ui.add_space(12.0);

                        ui.label(egui::RichText::new("Rayman 3 Installation Folder").font(semibold(17.5)).color(MIST));
                        ui.label(
                            egui::RichText::new(
                                "Point to your pre-installed Rayman 3 folder (or its Gamedatabin subfolder). \
                                 Original game files are read-only and never modified.",
                            )
                            .font(body(13.5))
                            .color(LILAC),
                        );
                        ui.add_space(8.0);
                        ui.add(egui::TextEdit::singleline(&mut self.folder_edit).desired_width(row_w - 8.0));
                        ui.add_space(8.0);
                        let picking = self.browse_rx.is_some();
                        ui.horizontal_wrapped(|ui| {
                            let f_ap = nav.slot();
                            nav.horizontal_step(f_ap, false, true);
                            let r_ap = primary_button(ui, "Apply Folder");
                            if f_ap.apply_ring(ui, &r_ap) || r_ap.clicked() {
                                let p = PathBuf::from(self.folder_edit.trim());
                                settings.game_dir = (!self.folder_edit.trim().is_empty()).then_some(p);
                                action = Some(Action::ReloadData);
                            }
                            let f_br = nav.slot();
                            nav.horizontal_step(f_br, true, true);
                            let r_br = ui.add_enabled(!picking, egui::Button::new(if picking { "Waiting…" } else { "Browse…" }));
                            if (f_br.apply_ring(ui, &r_br) && !picking) || r_br.clicked() {
                                let initial = (!self.folder_edit.trim().is_empty()).then(|| PathBuf::from(self.folder_edit.trim()));
                                self.start_folder_browse(BrowseTarget::GameFolder, "Select your Rayman 3 installation folder", initial);
                            }
                            let f_ad = nav.slot();
                            nav.horizontal_step(f_ad, true, false);
                            let r_ad = ui.button("Auto-Detect");
                            if f_ad.apply_ring(ui, &r_ad) || r_ad.clicked() {
                                if let Some(found) = r3_data::install::guess() {
                                    self.folder_edit = found.display().to_string();
                                    settings.game_dir = Some(found);
                                }
                                action = Some(Action::ReloadData);
                            }
                        });
                        if let Err(e) = data {
                            ui.add_space(6.0);
                            ui.colored_label(BERRY, e);
                        }
                        if let Some(note) = &self.browse_note {
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new(note).font(body(13.0)).color(ACCENT));
                        }

                        ui.add_space(24.0);
                        ui.separator();
                        ui.add_space(16.0);

                        ui.label(egui::RichText::new("Mods & Rework Folder").font(semibold(17.5)).color(MIST));
                        ui.label(
                            egui::RichText::new(
                                "Optional folder for custom HD textures, meshes, materials, and fonts. \
                                 Automatically uses a rework/ folder next to the game if present.",
                            )
                            .font(body(13.5))
                            .color(LILAC),
                        );
                        ui.add_space(8.0);
                        ui.add(egui::TextEdit::singleline(&mut self.rework_edit).desired_width(row_w - 8.0));
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            let has_reset = settings.rework_dir.is_some();
                            let edit = self.rework_edit.trim();
                            let f_ra = nav.slot();
                            nav.horizontal_step(f_ra, false, true);
                            let r_ra = ui.button("Apply Folder");
                            if (f_ra.apply_ring(ui, &r_ra) || r_ra.clicked()) && !edit.is_empty() {
                                let p = PathBuf::from(edit);
                                settings.rework_dir = (p != crate::rework::Rework::default_root()).then_some(p);
                                action = Some(Action::ReloadData);
                            }
                            let f_rb = nav.slot();
                            nav.horizontal_step(f_rb, true, true);
                            let r_rb = ui.add_enabled(!picking, egui::Button::new("Browse…"));
                            if (f_rb.apply_ring(ui, &r_rb) && !picking) || r_rb.clicked() {
                                let initial = (!self.rework_edit.trim().is_empty()).then(|| PathBuf::from(self.rework_edit.trim()));
                                self.start_folder_browse(BrowseTarget::ReworkFolder, "Select Mods & Rework folder", initial);
                            }
                            let f_ro = nav.slot();
                            nav.horizontal_step(f_ro, true, has_reset);
                            let r_ro = ui.button("Open Folder");
                            if f_ro.apply_ring(ui, &r_ro) || r_ro.clicked() {
                                let root = settings.rework().root().to_path_buf();
                                if let Err(e) = std::fs::create_dir_all(&root).and_then(|_| textures::open_path(&root)) {
                                    log::warn!("could not open {}: {e}", root.display());
                                }
                            }
                            if has_reset {
                                let f_rr = nav.slot();
                                nav.horizontal_step(f_rr, true, false);
                                let r_rr = ui.button("Reset Default");
                                if f_rr.apply_ring(ui, &r_rr) || r_rr.clicked() {
                                    settings.rework_dir = None;
                                    self.rework_edit = settings.rework().root().display().to_string();
                                    action = Some(Action::ReloadData);
                                }
                            }
                        });

                        ui.add_space(24.0);
                        ui.separator();
                        ui.add_space(16.0);

                        ui.label(egui::RichText::new("Video Cutscenes (Bink .bik)").font(semibold(17.5)).color(MIST));
                        ui.label(
                            egui::RichText::new(
                                "Doctor Otto, Roméo, and story FMVs decode using FFmpeg (detected automatically or stored locally).",
                            )
                            .font(body(13.5))
                            .color(LILAC),
                        );
                        ui.add_space(6.0);
                        let ff_ok = *self.ffmpeg_available.get_or_insert_with(video::is_ffmpeg_available);
                        match &self.ffmpeg_installer.state {
                            FfmpegInstallState::Working(msg) => {
                                status_pill(ui, msg, ACCENT);
                            }
                            FfmpegInstallState::Failed(err) => {
                                status_pill(ui, err, BERRY);
                            }
                            _ if ff_ok => {
                                status_pill(ui, "FFmpeg ready — Bink (.bik) cutscenes enabled", EMERALD);
                            }
                            _ => {
                                status_pill(ui, "FFmpeg not found — story FMVs will skip", ACCENT);
                            }
                        }
                        ui.add_space(8.0);
                        ui.horizontal_wrapped(|ui| {
                            let has_install = !ff_ok && FfmpegInstaller::can_auto_install();
                            if has_install {
                                let busy = self.ffmpeg_installer.is_busy();
                                let f_fi = nav.slot();
                                nav.horizontal_step(f_fi, false, true);
                                let r_fi = ui.add_enabled(
                                    !busy,
                                    egui::Button::new(
                                        egui::RichText::new(if busy { "Installing…" } else { "Install FFmpeg Automatically" })
                                            .color(NIGHT)
                                            .font(semibold(14.5)),
                                    )
                                    .fill(ACCENT),
                                );
                                if (f_fi.apply_ring(ui, &r_fi) && !busy) || r_fi.clicked() {
                                    self.ffmpeg_installer.start();
                                }
                            }
                            let f_fc = nav.slot();
                            nav.horizontal_step(f_fc, has_install, !ff_ok);
                            let r_fc = ui.button("Re-check FFmpeg");
                            if f_fc.apply_ring(ui, &r_fc) || r_fc.clicked() {
                                self.ffmpeg_available = Some(video::is_ffmpeg_available());
                            }
                            if !ff_ok {
                                let f_fd = nav.slot();
                                nav.horizontal_step(f_fd, true, false);
                                let r_fd = ui.button("FFmpeg Download Page");
                                if f_fd.apply_ring(ui, &r_fd) || r_fd.clicked() {
                                    open_external_url("https://ffmpeg.org/download.html");
                                }
                            }
                        });

                        ui.add_space(24.0);
                        ui.separator();
                        ui.add_space(16.0);

                        ui.label(
                            egui::RichText::new(format!("Updates · Remaster Havoc v{}", updater::CURRENT_VERSION))
                                .font(semibold(17.5))
                                .color(MIST),
                        );
                        ui.add_space(6.0);
                        let mut opt_check = false;
                        let mut opt_install: Option<updater::UpdateInfo> = None;
                        let mut opt_restart: Option<PathBuf> = None;
                        let mut opt_open_url: Option<String> = None;
                        match &self.updater.state {
                            UpdateState::Checking { .. } => {
                                status_pill(ui, "Checking GitHub for updates…", ACCENT);
                            }
                            UpdateState::Available(info) => {
                                status_pill(ui, &format!("Update available: {}", info.tag_name), ACCENT);
                            }
                            UpdateState::Downloading { downloaded, total, .. } => {
                                let pct = if *total > 0 { ((*downloaded as f64 / *total as f64) * 100.0).min(100.0) as u32 } else { 0 };
                                status_pill(ui, &format!("Downloading update… {pct}%"), ACCENT);
                            }
                            UpdateState::Installing { .. } => {
                                status_pill(ui, "Installing update…", ACCENT);
                            }
                            UpdateState::ReadyToRestart { version, .. } => {
                                status_pill(ui, &format!("v{version} installed — restart required"), EMERALD);
                            }
                            UpdateState::UpToDate { latest, .. } => {
                                let label = match latest {
                                    Some(tag) => format!("Up to date (latest on GitHub: {tag})"),
                                    None => "Up to date".to_owned(),
                                };
                                status_pill(ui, &label, EMERALD);
                            }
                            UpdateState::Failed { message, .. } => {
                                status_pill(ui, message, BERRY);
                            }
                            UpdateState::Idle => {
                                status_pill(ui, "Not checked yet", LILAC);
                            }
                        }
                        ui.add_space(10.0);
                        ui.horizontal_wrapped(|ui| {
                            let busy = self.updater.is_busy();
                            let f_chk = nav.slot();
                            nav.horizontal_step(f_chk, false, true);
                            let r_chk = ui.add_enabled(!busy, egui::Button::new(if busy { "Working…" } else { "Check for Updates" }));
                            if (f_chk.apply_ring(ui, &r_chk) && !busy) || r_chk.clicked() {
                                opt_check = true;
                            }
                            if let UpdateState::Available(info) = &self.updater.state {
                                if info.asset.is_some() {
                                    let f_up = nav.slot();
                                    nav.horizontal_step(f_up, true, true);
                                    let r_up = primary_button(ui, &format!("Update & Restart ({})", info.tag_name));
                                    if f_up.apply_ring(ui, &r_up) || r_up.clicked() {
                                        opt_install = Some(info.clone());
                                    }
                                }
                            }
                            if let UpdateState::ReadyToRestart { exe_path, .. } = &self.updater.state {
                                let f_rs = nav.slot();
                                nav.horizontal_step(f_rs, true, true);
                                let r_rs = ui.add(
                                    egui::Button::new(egui::RichText::new("Restart Now").color(NIGHT).font(semibold(15.0)))
                                        .fill(EMERALD),
                                );
                                if f_rs.apply_ring(ui, &r_rs) || r_rs.clicked() {
                                    opt_restart = Some(exe_path.clone());
                                }
                            }
                            let f_gh = nav.slot();
                            nav.horizontal_step(f_gh, true, false);
                            let r_gh = ui.button("GitHub Releases");
                            if f_gh.apply_ring(ui, &r_gh) || r_gh.clicked() {
                                opt_open_url = Some(updater::RELEASES_PAGE_URL.to_owned());
                            }
                        });
                        if opt_check {
                            self.updater.start_check(true);
                        }
                        if let Some(info) = opt_install {
                            self.updater.start_update(info);
                        }
                        if let Some(exe) = opt_restart {
                            action = Some(Action::RestartAfterUpdate(exe));
                        }
                        if let Some(url) = opt_open_url {
                            open_external_url(&url);
                        }
                        ui.add_space(10.0);
                        let f = nav.slot();
                        if f.toggled() {
                            settings.updates.check_on_startup = !settings.updates.check_on_startup;
                        }
                        setting_row(
                            ui,
                            row_w,
                            "Check for updates on startup",
                            "Check GitHub in the background when opening the main menu.",
                            f,
                            |ui| {
                                toggle(ui, &mut settings.updates.check_on_startup);
                            },
                        );
                        let f = nav.slot();
                        if f.toggled() {
                            settings.updates.auto_update = !settings.updates.auto_update;
                        }
                        setting_row(
                            ui,
                            row_w,
                            "Auto-update automatically",
                            "Download and install new releases automatically when found.",
                            f,
                            |ui| {
                                toggle(ui, &mut settings.updates.auto_update);
                            },
                        );
                    });
            }
        }
        self.options_item_count = nav.count.max(1);
        if nav.apply_horizontal_jump(&mut self.options_focus, self.options_item_count) {
            ui.ctx().request_repaint();
        }
        if self.options_focus >= self.options_item_count {
            self.options_focus = self.options_item_count - 1;
        }
        if *settings != before && action.is_none() {
            action = Some(Action::SettingsChanged);
        }
        action
    }

    fn play_page(
        &mut self,
        ui: &mut egui::Ui,
        data: &Result<GameData, String>,
        saves: &SaveBank,
        pad: GamepadFrame,
        page_nav: PageNav,
        actions: &mut Vec<Action>,
    ) {
        let panel_w = ui.max_rect().width().min(820.0);
        ui.set_max_width(panel_w);
        ui.add_space(2.0);
        ui.label(egui::RichText::new("Campaign").font(display(36.0)).color(MIST));
        ui.add_space(8.0);
        let Ok(game_data) = data else {
            if let Err(e) = data {
                status_pill(ui, "Rayman 3 Installation Required", BERRY);
                ui.add_space(10.0);
                ui.colored_label(BERRY, e);
                ui.add_space(10.0);
                let resp = primary_button(ui, "Set Rayman 3 Folder");
                if page_nav.show_focus {
                    paint_focus_ring(ui, resp.rect, 8.0);
                }
                if resp.clicked() || page_nav.activate {
                    self.options_tab = 3;
                    self.options_focus = 0;
                    self.page = Page::Options;
                }
            }
            return;
        };

        // L1 / R1 switches active save slot from anywhere on Page::Play
        if pad.l1_pressed {
            let prev = (saves.active_slot + SLOT_COUNT - 1) % SLOT_COUNT;
            self.confirm_delete_slot = None;
            self.confirm_overwrite_slot = None;
            self.expanded_world = None;
            actions.push(Action::SelectSlot(prev));
        } else if pad.r1_pressed {
            let next = (saves.active_slot + 1) % SLOT_COUNT;
            self.confirm_delete_slot = None;
            self.confirm_overwrite_slot = None;
            self.expanded_world = None;
            actions.push(Action::SelectSlot(next));
        }

        let count = self.play_item_count.max(1);
        if self.play_focus >= count {
            self.play_focus = count - 1;
        }
        let action_bar_count = if saves.slot(saves.active_slot).is_some() {
            1 + usize::from(saves.quicksave.is_some())
                + if self.confirm_overwrite_slot == Some(saves.active_slot) { 2 } else { 1 }
                + if self.confirm_delete_slot == Some(saves.active_slot) { 2 } else { 1 }
        } else {
            1
        };
        let action_bar_end = 1 + action_bar_count;
        let in_action_bar = self.play_focus >= 1 && self.play_focus < action_bar_end;
        let mut moved = false;
        if page_nav.down {
            self.play_focus = (self.play_focus + 1) % count;
            moved = true;
        } else if page_nav.up {
            self.play_focus = (self.play_focus + count - 1) % count;
            moved = true;
        } else if in_action_bar && page_nav.right && self.play_focus + 1 < action_bar_end {
            self.play_focus += 1;
            moved = true;
        } else if in_action_bar && page_nav.left && self.play_focus > 1 {
            self.play_focus -= 1;
            moved = true;
        }
        let mut nav = RowNav::new(
            self.play_focus,
            page_nav.show_focus,
            moved,
            !in_action_bar && page_nav.left,
            !in_action_bar && page_nav.right,
            page_nav.activate,
        );

        // Row 0: 3 Campaign Save Slot Cards side-by-side (Left / Right selects slot when focused)
        let f_slots = nav.slot();
        if f_slots.left {
            let prev = (saves.active_slot + SLOT_COUNT - 1) % SLOT_COUNT;
            self.confirm_delete_slot = None;
            self.confirm_overwrite_slot = None;
            self.expanded_world = None;
            actions.push(Action::SelectSlot(prev));
        } else if f_slots.right {
            let next = (saves.active_slot + 1) % SLOT_COUNT;
            self.confirm_delete_slot = None;
            self.confirm_overwrite_slot = None;
            self.expanded_world = None;
            actions.push(Action::SelectSlot(next));
        }

        let gap = 10.0;
        let card_w = ((panel_w - gap * (SLOT_COUNT as f32 - 1.0)) / SLOT_COUNT as f32).floor().max(160.0);
        let card_h = 114.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for idx in 0..SLOT_COUNT {
                let selected = saves.active_slot == idx;
                let slot_state = saves.slot(idx);
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(card_w, card_h), egui::Sense::click());
                if resp.clicked() && !selected {
                    self.confirm_delete_slot = None;
                    self.confirm_overwrite_slot = None;
                    self.expanded_world = None;
                    actions.push(Action::SelectSlot(idx));
                }
                let fill = if selected {
                    DUSK_HI
                } else if resp.hovered() {
                    DUSK_HI.gamma_multiply(0.85)
                } else {
                    DUSK
                };
                let stroke = if selected && f_slots.highlight {
                    egui::Stroke::new(2.8, MIST)
                } else if selected {
                    egui::Stroke::new(2.0, ACCENT)
                } else {
                    egui::Stroke::new(1.0, DUSK_HI)
                };
                let p = ui.painter();
                p.rect_filled(rect, 10.0, fill);
                p.rect_stroke(rect, 10.0, stroke, egui::StrokeKind::Inside);
                if selected && f_slots.highlight {
                    paint_focus_ring(ui, rect, 10.0);
                }

                let inner = rect.shrink2(egui::vec2(12.0, 8.0));
                ui.scope_builder(
                    egui::UiBuilder::new()
                        .max_rect(inner)
                        .layout(egui::Layout::top_down(egui::Align::Min)),
                    |ui| {
                        ui.set_width(inner.width());
                        ui.spacing_mut().item_spacing.y = 2.5;
                        ui.allocate_ui_with_layout(
                            egui::vec2(inner.width(), 19.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.label(
                                    egui::RichText::new(format!("Slot {}", idx + 1))
                                        .font(semibold(14.5))
                                        .color(if selected { MIST } else { LILAC }),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if let Some(s) = slot_state {
                                        if s.end_of_game {
                                            ui.label(egui::RichText::new("★ 100%").font(semibold(13.0)).color(EMERALD));
                                        } else {
                                            let pct = (s.completion_fraction() * 100.0).round() as u32;
                                            ui.label(egui::RichText::new(format!("{pct}%")).font(semibold(13.0)).color(ACCENT));
                                        }
                                    } else {
                                        ui.label(egui::RichText::new("Empty").font(body(12.0)).color(LILAC.gamma_multiply(0.75)));
                                    }
                                });
                            },
                        );
                        if let Some(s) = slot_state {
                            let cont = s.continue_level();
                            let (world_name, stage_title) = r3_sim::campaign::find_stage(&cont)
                                .map(|(_, w, st)| (w.name, st.title))
                                .unwrap_or(("Rayman 3", cont.as_str()));
                            ui.add(egui::Label::new(egui::RichText::new(world_name).font(semibold(13.5)).color(MIST)).truncate());
                            ui.add(egui::Label::new(egui::RichText::new(stage_title).font(body(12.0)).color(LILAC)).truncate());
                            ui.add_space(4.0);
                            let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(inner.width(), 5.0), egui::Sense::hover());
                            ui.painter().rect_filled(bar_rect, 2.5, NIGHT_DEEP);
                            let frac = s.completion_fraction().max(0.03);
                            let fill_rect = egui::Rect::from_min_size(
                                bar_rect.min,
                                egui::vec2(bar_rect.width() * frac, bar_rect.height()),
                            );
                            ui.painter().rect_filled(fill_rect, 2.5, if s.end_of_game { EMERALD } else { ACCENT });
                            ui.add_space(3.0);
                            let time = save::format_play_time(s.play_time_secs);
                            let footer = format!(
                                "Score {} · Cages {} · {time}",
                                group_digits(s.total_score().max(0) as usize),
                                s.total_cages()
                            );
                            ui.add(egui::Label::new(egui::RichText::new(footer).font(body(11.5)).color(LILAC)).truncate());
                        } else {
                            ui.add_space(14.0);
                            ui.label(egui::RichText::new("No saved progress").font(body(13.0)).color(LILAC));
                            ui.label(egui::RichText::new("Select to start here").font(body(11.5)).color(LILAC.gamma_multiply(0.7)));
                        }
                    },
                );
                ui.advance_cursor_after_rect(rect);
            }
        });

        ui.add_space(10.0);
        let slot = saves.active_slot;
        let active_save = saves.slot(slot);

        // Primary action bar for the active save slot
        ui.horizontal_wrapped(|ui| {
            if let Some(s) = active_save {
                let cont = s.continue_level();
                let cont_title = r3_sim::campaign::find_stage(&cont)
                    .map(|(_, _, st)| st.title)
                    .unwrap_or(cont.as_str());
                let f_cont = nav.slot();
                let r_cont = primary_button(ui, &format!("Continue · {cont_title}"));
                if f_cont.apply_ring(ui, &r_cont) || r_cont.clicked() {
                    self.confirm_delete_slot = None;
                    self.confirm_overwrite_slot = None;
                    actions.push(Action::ContinueCampaign { slot });
                }

                if let Some(qs) = saves.quicksave.as_ref() {
                    let f_qs = nav.slot();
                    let qs_accent = egui::Color32::from_rgb(132, 228, 255);
                    let qs_btn = format!("Load Last Quicksave · {} ({})", qs.stage_title(), qs.time_label());
                    let r_qs = ui
                        .add(
                            egui::Button::new(egui::RichText::new(qs_btn).font(semibold(14.5)).color(qs_accent))
                                .fill(NIGHT_DEEP)
                                .stroke(egui::Stroke::new(1.4, qs_accent.gamma_multiply(0.75)))
                                .corner_radius(8.0)
                                .min_size(egui::vec2(0.0, 38.0)),
                        )
                        .on_hover_text(format!("Exact spot in {} · Saved {}", qs.world_and_stage(), qs.time_label()));
                    if f_qs.apply_ring(ui, &r_qs) || r_qs.clicked() {
                        self.confirm_delete_slot = None;
                        self.confirm_overwrite_slot = None;
                        actions.push(Action::LoadQuicksave);
                    }
                }

                if self.confirm_overwrite_slot == Some(slot) {
                    ui.label(egui::RichText::new(format!("Reset Slot {}?", slot + 1)).color(ACCENT).font(semibold(14.0)));
                    let f_cr = nav.slot();
                    let r_cr = ui.add(egui::Button::new(egui::RichText::new("Confirm Reset").color(NIGHT).font(semibold(14.0))).fill(BERRY));
                    if f_cr.apply_ring(ui, &r_cr) || r_cr.clicked() {
                        self.confirm_overwrite_slot = None;
                        actions.push(Action::NewCampaign { slot });
                    }
                    let f_cc = nav.slot();
                    let r_cc = ui.button("Cancel");
                    if f_cc.apply_ring(ui, &r_cc) || r_cc.clicked() {
                        self.confirm_overwrite_slot = None;
                    }
                } else {
                    let f_nc = nav.slot();
                    let r_nc = ui.button("New Campaign");
                    if f_nc.apply_ring(ui, &r_nc) || r_nc.clicked() {
                        self.confirm_delete_slot = None;
                        self.confirm_overwrite_slot = Some(slot);
                    }
                }

                if self.confirm_delete_slot == Some(slot) {
                    ui.label(egui::RichText::new(format!("Delete Slot {}?", slot + 1)).color(BERRY).font(semibold(14.0)));
                    let f_cd = nav.slot();
                    let r_cd = ui.add(egui::Button::new(egui::RichText::new("Confirm Delete").color(NIGHT).font(semibold(14.0))).fill(BERRY));
                    if f_cd.apply_ring(ui, &r_cd) || r_cd.clicked() {
                        self.confirm_delete_slot = None;
                        actions.push(Action::DeleteSlot(slot));
                    }
                    let f_cc = nav.slot();
                    let r_cc = ui.button("Cancel");
                    if f_cc.apply_ring(ui, &r_cc) || r_cc.clicked() {
                        self.confirm_delete_slot = None;
                    }
                } else {
                    let f_ds = nav.slot();
                    let r_ds = ui.add(egui::Button::new(egui::RichText::new("Delete Slot").color(BERRY)));
                    if f_ds.apply_ring(ui, &r_ds) || r_ds.clicked() {
                        self.confirm_overwrite_slot = None;
                        self.confirm_delete_slot = Some(slot);
                    }
                }
            } else {
                let f_sn = nav.slot();
                let r_sn = primary_button(ui, &format!("Start New Campaign (Slot {})", slot + 1));
                if f_sn.apply_ring(ui, &r_sn) || r_sn.clicked() {
                    actions.push(Action::NewCampaign { slot });
                }
                ui.label(
                    egui::RichText::new("Begins at The Fairy Council. Auto-saves at every stage.")
                        .color(LILAC)
                        .font(body(13.0)),
                );
            }
        });

        ui.add_space(12.0);
        let total_stages = r3_sim::campaign::playable_stage_count();
        let done_stages = active_save.map_or(0, |s| {
            if s.end_of_game {
                total_stages
            } else {
                r3_sim::campaign::all_stages()
                    .filter(|st| st.playable && s.completed_levels.contains(st.id))
                    .count()
            }
        });
        let total_cages = active_save.map_or(0, |s| s.total_cages());
        ui.allocate_ui_with_layout(
            egui::vec2(panel_w, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(egui::RichText::new("Chapters · 9 Worlds").font(semibold(17.5)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{done_stages}/{total_stages} stages · {total_cages}/{} cages",
                            r3_sim::campaign::TOTAL_CAMPAIGN_CAGES
                        ))
                        .font(body(13.0))
                        .color(LILAC),
                    );
                });
            },
        );
        ui.add_space(4.0);

        let list_h = (ui.available_height() - 24.0).max(160.0);
        let row_w = (panel_w - 14.0).max(300.0);
        egui::ScrollArea::vertical()
            .id_salt("campaign_worlds")
            .max_height(list_h)
            .max_width(panel_w)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(row_w);
                ui.spacing_mut().item_spacing.y = 6.0;

                for world in r3_sim::campaign::CAMPAIGN_WORLDS {
                    let unlocked = active_save.map_or(world.env == 1, |s| s.is_world_unlocked(world.env));
                    let (done, total) = active_save.map_or((0, world.playable_count()), |s| s.world_progress(world.env));
                    let completed = active_save.is_some() && total > 0 && done >= total;
                    let is_revisit = active_save.is_some_and(|s| s.end_of_game || world.env < s.furthest_env());
                    let is_expanded = unlocked && self.expanded_world == Some(world.env);
                    let w_score = active_save.map_or(0, |s| s.world_score(world.env));
                    let w_cages = active_save.map_or(0, |s| s.world_cages(world.env));
                    let f_world = if unlocked { nav.slot() } else { SlotFocus::disabled() };
                    if unlocked && f_world.right {
                        self.expanded_world = if is_expanded { None } else { Some(world.env) };
                    } else if unlocked && f_world.left && is_expanded {
                        self.expanded_world = None;
                    }

                    let bg = if f_world.highlight {
                        DUSK_HI
                    } else if unlocked {
                        DUSK
                    } else {
                        NIGHT_DEEP.gamma_multiply(0.85)
                    };
                    let frame_resp = egui::Frame::NONE
                        .fill(bg)
                        .stroke(if f_world.highlight {
                            egui::Stroke::new(2.0, ACCENT)
                        } else {
                            egui::Stroke::NONE
                        })
                        .corner_radius(8.0)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            let inner_w = (row_w - 24.0).max(200.0);
                            ui.set_width(inner_w);
                            ui.allocate_ui_with_layout(
                                egui::vec2(inner_w, 28.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    let (chev_rect, chev_resp) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::click());
                                    let c = chev_rect.center();
                                    let chev_col = if unlocked { LILAC } else { LILAC.gamma_multiply(0.4) };
                                    if unlocked {
                                        let pts = if is_expanded {
                                            vec![
                                                Pos2::new(c.x - 4.0, c.y - 2.5),
                                                Pos2::new(c.x + 4.0, c.y - 2.5),
                                                Pos2::new(c.x, c.y + 3.5),
                                            ]
                                        } else {
                                            vec![
                                                Pos2::new(c.x - 2.5, c.y - 4.0),
                                                Pos2::new(c.x + 3.5, c.y),
                                                Pos2::new(c.x - 2.5, c.y + 4.0),
                                            ]
                                        };
                                        ui.painter().add(egui::Shape::convex_polygon(pts, chev_col, egui::Stroke::NONE));
                                    } else {
                                        ui.painter().circle_filled(c, 2.2, chev_col);
                                    }

                                    let title_text = format!("{}. {}", world.env, world.name);
                                    let title_color = if f_world.highlight {
                                        ACCENT
                                    } else if unlocked {
                                        MIST
                                    } else {
                                        LILAC.gamma_multiply(0.55)
                                    };
                                    let header_resp = ui.add(
                                        egui::Button::new(egui::RichText::new(title_text).font(semibold(14.5)).color(title_color))
                                            .frame(false),
                                    );
                                    if unlocked && (header_resp.clicked() || chev_resp.clicked()) {
                                        self.expanded_world = if is_expanded { None } else { Some(world.env) };
                                    }

                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if unlocked {
                                            let has_first = game_data
                                                .levels
                                                .iter()
                                                .any(|l| l.eq_ignore_ascii_case(world.first_stage().id));
                                            if has_first {
                                                let btn_label = if active_save.is_none() {
                                                    "Start"
                                                } else if is_revisit {
                                                    "Replay"
                                                } else {
                                                    "Play"
                                                };
                                                let btn = egui::Button::new(
                                                    egui::RichText::new(btn_label)
                                                        .font(semibold(13.0))
                                                        .color(if is_revisit { MIST } else { NIGHT }),
                                                )
                                                .fill(if is_revisit { DUSK_HI } else { ACCENT })
                                                .stroke(if f_world.highlight {
                                                    egui::Stroke::new(1.5, MIST)
                                                } else {
                                                    egui::Stroke::NONE
                                                })
                                                .min_size(egui::vec2(64.0, 25.0));
                                                if ui.add(btn).clicked() || f_world.activate {
                                                    if active_save.is_none() {
                                                        actions.push(Action::NewCampaign { slot });
                                                    } else {
                                                        let level = if !is_revisit {
                                                            active_save
                                                                .and_then(|s| {
                                                                    let cont = s.continue_level();
                                                                    r3_sim::campaign::find_stage(&cont)
                                                                        .filter(|(_, w, _)| w.env == world.env)
                                                                        .map(|_| cont)
                                                                })
                                                                .unwrap_or_else(|| world.first_stage().id.to_owned())
                                                        } else {
                                                            world.first_stage().id.to_owned()
                                                        };
                                                        actions.push(Action::PlayCampaignStage { slot, level, revisit: is_revisit });
                                                    }
                                                }
                                            }
                                            let (badge, badge_col) = if completed {
                                                ("Complete".to_owned(), EMERALD)
                                            } else if active_save.is_some() {
                                                (format!("{done}/{total}"), ACCENT)
                                            } else {
                                                ("Ready".to_owned(), LILAC)
                                            };
                                            ui.label(egui::RichText::new(badge).font(semibold(12.5)).color(badge_col));
                                            if w_score > 0 || w_cages > 0 {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} pts · {} cages",
                                                        group_digits(w_score.max(0) as usize),
                                                        w_cages
                                                    ))
                                                    .font(body(12.0))
                                                    .color(LILAC),
                                                );
                                            }
                                        } else {
                                            ui.label(
                                                egui::RichText::new("Locked")
                                                    .font(body(12.5))
                                                    .color(LILAC.gamma_multiply(0.55)),
                                            );
                                        }
                                    });
                                },
                            );

                            if is_expanded {
                                ui.add_space(4.0);
                                let cont_level = active_save.map(r3_sim::SaveState::continue_level);
                                for stage in world.stages.iter().filter(|st| st.playable) {
                                    let st_unlocked = active_save.map_or(stage.id == "intro_10", |s| s.is_stage_unlocked(stage.id));
                                    let st_done = active_save.is_some_and(|s| s.end_of_game || s.completed_levels.contains(stage.id));
                                    let st_current = cont_level.as_deref() == Some(stage.id);
                                    let st_playable = st_unlocked
                                        && game_data.levels.iter().any(|l| l.eq_ignore_ascii_case(stage.id));
                                    let f_stage = if st_playable { nav.slot() } else { SlotFocus::disabled() };
                                    if f_stage.left {
                                        self.expanded_world = None;
                                    }
                                    let st_resp = ui.allocate_ui_with_layout(
                                        egui::vec2(inner_w, 25.0),
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            if f_stage.highlight {
                                                ui.painter().rect_filled(ui.max_rect(), 5.0, DUSK_HI);
                                                ui.painter().rect_stroke(ui.max_rect(), 5.0, egui::Stroke::new(1.5, ACCENT), egui::StrokeKind::Inside);
                                            }
                                            ui.add_space(18.0);
                                            let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                                            let dc = dot_rect.center();
                                            if st_done {
                                                ui.painter().circle_filled(dc, 4.0, EMERALD);
                                            } else if st_current {
                                                ui.painter().circle_filled(dc, 4.0, ACCENT);
                                            } else if st_unlocked {
                                                ui.painter().circle_stroke(dc, 3.5, egui::Stroke::new(1.4, LILAC));
                                            } else {
                                                ui.painter().circle_filled(dc, 2.0, LILAC.gamma_multiply(0.45));
                                            }
                                            ui.label(
                                                egui::RichText::new(stage.title)
                                                    .font(body(13.5))
                                                    .color(if f_stage.highlight {
                                                        ACCENT
                                                    } else if st_unlocked {
                                                        MIST
                                                    } else {
                                                        LILAC.gamma_multiply(0.5)
                                                    }),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if st_playable {
                                                    let s_btn = ui.add(
                                                        egui::Button::new(
                                                            egui::RichText::new(if is_revisit { "Replay" } else { "Play" })
                                                                .font(body(12.0))
                                                                .color(if f_stage.highlight { NIGHT } else { MIST }),
                                                        )
                                                        .fill(if f_stage.highlight { ACCENT } else { DUSK_HI })
                                                        .min_size(egui::vec2(56.0, 22.0)),
                                                    );
                                                    if s_btn.clicked() || f_stage.activate {
                                                        if active_save.is_none() {
                                                            actions.push(Action::NewCampaign { slot });
                                                        } else {
                                                            actions.push(Action::PlayCampaignStage {
                                                                slot,
                                                                level: stage.id.to_owned(),
                                                                revisit: is_revisit,
                                                            });
                                                        }
                                                    }
                                                }
                                            });
                                        },
                                    );
                                    if f_stage.should_scroll {
                                        ui.scroll_to_rect(st_resp.response.rect.expand(10.0), None);
                                    }
                                }
                            }
                        });
                    if f_world.should_scroll {
                        ui.scroll_to_rect(frame_resp.response.rect.expand(12.0), None);
                    }
                }
            });

        self.play_item_count = nav.count.max(1);
        if self.play_focus >= self.play_item_count {
            self.play_focus = self.play_item_count - 1;
        }

        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("Looking to explore any stage freely without affecting saves? Open Extras → Level Explorer.")
                .font(body(12.5))
                .color(LILAC.gamma_multiply(0.8)),
        );
    }
}

const MENU_SIZES: [(&str, f32); 4] = [("Small", 0.85), ("Normal", 1.0), ("Large", 1.2), ("Larger", 1.4)];

/// Per-frame directional + confirm navigation snapshot passed into menu sub-pages.
#[derive(Debug, Clone, Copy, Default)]
struct PageNav {
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    activate: bool,
    show_focus: bool,
}

/// Linear focus cursor over the enabled interactive rows/buttons of a menu page or settings tab.
pub(crate) struct RowNav {
    focus: usize,
    show_focus: bool,
    moved: bool,
    left: bool,
    right: bool,
    activate: bool,
    pub(crate) count: usize,
    horizontal_jump: i32,
}

impl RowNav {
    pub(crate) fn new(focus: usize, show_focus: bool, moved: bool, left: bool, right: bool, activate: bool) -> Self {
        Self { focus, show_focus, moved, left, right, activate, count: 0, horizontal_jump: 0 }
    }

    pub(crate) fn show_focus(&self) -> bool {
        self.show_focus
    }

    pub(crate) fn slot(&mut self) -> SlotFocus {
        let idx = self.count;
        self.count += 1;
        let is_focus = idx == self.focus;
        SlotFocus {
            highlight: is_focus && self.show_focus,
            should_scroll: is_focus && self.moved,
            left: is_focus && self.left,
            right: is_focus && self.right,
            activate: is_focus && self.activate,
        }
    }

    /// Allows D-Pad/Arrow Left & Right to move between adjacent buttons inside a horizontal button strip.
    pub(crate) fn horizontal_step(&mut self, slot: SlotFocus, can_left: bool, can_right: bool) {
        if slot.left && can_left {
            self.horizontal_jump = -1;
        } else if slot.right && can_right {
            self.horizontal_jump = 1;
        }
    }

    /// Applies any queued horizontal button-strip focus jump and returns `true` when focus changed.
    pub(crate) fn apply_horizontal_jump(&self, focus: &mut usize, count: usize) -> bool {
        if self.horizontal_jump == 0 || count == 0 {
            return false;
        }
        let next = (*focus as isize + self.horizontal_jump as isize).clamp(0, (count - 1) as isize) as usize;
        if next != *focus {
            *focus = next;
            true
        } else {
            false
        }
    }
}

/// Focus and controller/keyboard action state for a single interactive row or button.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotFocus {
    pub(crate) highlight: bool,
    pub(crate) should_scroll: bool,
    pub(crate) left: bool,
    pub(crate) right: bool,
    pub(crate) activate: bool,
}

impl SlotFocus {
    pub(crate) fn disabled() -> Self {
        Self::default()
    }

    /// True if a boolean toggle on this focused row was flipped via Confirm or Left/Right.
    pub(crate) fn toggled(self) -> bool {
        self.activate || self.left || self.right
    }

    /// Direction (`-1` or `+1`) to step a segmented selector (`Left`/`Right` or `Confirm` cycles forward).
    pub(crate) fn cycle_delta(self) -> Option<i32> {
        if self.left {
            Some(-1)
        } else if self.right || self.activate {
            Some(1)
        } else {
            None
        }
    }

    /// Direction (`-1.0` or `+1.0`) to step a numeric slider via `Left`/`Right`.
    pub(crate) fn slider_delta(self) -> Option<f32> {
        if self.left {
            Some(-1.0)
        } else if self.right {
            Some(1.0)
        } else {
            None
        }
    }

    /// Draws an unmistakable accent highlight ring around a focused button, scrolls it into view
    /// if focus just moved to it, and returns `true` when activated by controller/keyboard.
    pub(crate) fn apply_ring(self, ui: &mut egui::Ui, resp: &egui::Response) -> bool {
        if self.highlight {
            paint_focus_ring(ui, resp.rect, 8.0);
        }
        if self.should_scroll {
            ui.scroll_to_rect(resp.rect.expand(14.0), None);
        }
        self.activate
    }

    /// Paints a subtle glowing highlight backdrop and left accent bar for a focused settings row.
    pub(crate) fn paint_row_bg(self, ui: &mut egui::Ui, row: Rect) {
        if self.highlight {
            let bg = row.shrink2(Vec2::new(0.0, 2.0));
            ui.painter().rect_filled(bg, 8.0, DUSK_HI.gamma_multiply(0.55));
            ui.painter().rect_stroke(bg, 8.0, egui::Stroke::new(1.2, ACCENT.gamma_multiply(0.85)), egui::StrokeKind::Inside);
            let bar = Rect::from_min_size(Pos2::new(bg.min.x + 1.0, bg.min.y + 6.0), Vec2::new(3.5, (bg.height() - 12.0).max(4.0)));
            ui.painter().rect_filled(bar, 2.0, ACCENT);
        }
        if self.should_scroll {
            ui.scroll_to_rect(row.expand(14.0), None);
        }
    }
}

pub(crate) fn paint_focus_ring(ui: &egui::Ui, rect: Rect, rounding: f32) {
    ui.painter().rect_stroke(
        rect.expand(2.5),
        rounding + 2.0,
        egui::Stroke::new(2.5, MIST),
        egui::StrokeKind::Outside,
    );
    ui.painter().rect_stroke(
        rect.expand(1.0),
        rounding + 1.0,
        egui::Stroke::new(1.5, ACCENT),
        egui::StrokeKind::Outside,
    );
}

pub(crate) fn bumper_badge(ui: &mut egui::Ui, text: &str) {
    egui::Frame::NONE
        .fill(DUSK_HI)
        .stroke(egui::Stroke::new(1.0, ACCENT.gamma_multiply(0.65)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).font(semibold(12.0)).color(ACCENT));
        });
}

pub(crate) fn cycle_option<T: Copy + PartialEq>(value: &mut T, choices: &[T], delta: i32) -> bool {
    let len = choices.len();
    if len == 0 || delta == 0 {
        return false;
    }
    let cur = choices.iter().position(|c| c == value).unwrap_or(0);
    let next = if delta > 0 { (cur + 1) % len } else { (cur + len - 1) % len };
    if choices[next] != *value {
        *value = choices[next];
        true
    } else {
        false
    }
}

pub(crate) fn step_f32(value: &mut f32, delta: f32, min: f32, max: f32) {
    let next = (*value + delta).clamp(min, max);
    // Snap cleanly to 2 decimal places so repeated ±5% / ±2% steps never accumulate float drift.
    *value = (next * 100.0).round() / 100.0;
}

/// One settings row: label and description on the left, control aligned on the right,
/// with controller/keyboard focus highlight and auto-scroll.
fn setting_row(ui: &mut egui::Ui, row_w: f32, label: &str, note: &str, focus: SlotFocus, control: impl FnOnce(&mut egui::Ui)) {
    let row = Rect::from_min_size(ui.cursor().min, Vec2::new(row_w, 60.0));
    focus.paint_row_bg(ui, row);
    ui.painter().line_segment(
        [Pos2::new(row.min.x, row.max.y), Pos2::new(row.max.x, row.max.y)],
        egui::Stroke::new(1.0, DUSK),
    );
    let text = Rect::from_min_max(row.min + Vec2::new(10.0, 0.0), Pos2::new(row.min.x + row.width() * 0.48 - 14.0, row.max.y));
    ui.scope_builder(egui::UiBuilder::new().max_rect(text).layout(egui::Layout::top_down(egui::Align::Min)), |ui| {
        ui.add_space(6.0);
        ui.label(egui::RichText::new(label).font(semibold(16.0)).color(if focus.highlight { ACCENT } else { MIST }));
        ui.label(egui::RichText::new(note).color(LILAC).font(body(13.0)));
    });
    let split = row.min.x + row.width() * 0.48;
    let control_rect = Rect::from_min_max(Pos2::new(split, row.min.y), row.max);
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(control_rect).layout(egui::Layout::left_to_right(egui::Align::Center)),
        control,
    );
    ui.advance_cursor_after_rect(row);
    ui.add_space(6.0);
}

fn slider_setting_row(
    ui: &mut egui::Ui,
    row_w: f32,
    label: &str,
    note: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    focus: SlotFocus,
) {
    setting_row(ui, row_w, label, note, focus, |ui| {
        ui.add(egui::Slider::new(value, range).show_value(false));
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(format!("{:>3}%", (*value * 100.0).round() as i32))
                .font(semibold(13.5))
                .color(if focus.highlight { ACCENT } else { LILAC }),
        );
    });
}

/// Opens a native OS folder selection dialog without extra crate dependencies.
fn pick_folder_native(title: &str, initial: Option<&std::path::Path>) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let init_line = initial
            .and_then(|p| p.to_str())
            .map(|s| format!("$dlg.SelectedPath = '{}';", s.replace('\'', "''")))
            .unwrap_or_default();
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $dlg = New-Object System.Windows.Forms.FolderBrowserDialog; \
             $dlg.Description = '{}'; \
             {init_line} \
             if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $dlg.SelectedPath }}",
            title.replace('\'', "''")
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", &script])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        return (!s.is_empty()).then(|| PathBuf::from(s));
    }

    #[cfg(target_os = "macos")]
    {
        let script = format!("POSIX path of (choose folder with prompt \"{}\")", title.replace('"', "\\\""));
        let out = Command::new("osascript").args(["-e", &script]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        return (!s.is_empty()).then(|| PathBuf::from(s));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        // Try `zenity` (GNOME / GTK) first, then `kdialog` (KDE / Plasma).
        let mut zenity = Command::new("zenity");
        zenity.args(["--file-selection", "--directory", "--title", title]);
        if let Some(dir) = initial.filter(|d| d.is_dir()) {
            zenity.arg(format!("--filename={}/", dir.display()));
        }
        if let Ok(out) = zenity.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                return (!s.is_empty()).then(|| PathBuf::from(s));
            }
            return None;
        }

        let mut kdialog = Command::new("kdialog");
        kdialog.arg("--getexistingdirectory");
        if let Some(dir) = initial.filter(|d| d.is_dir()) {
            kdialog.arg(dir);
        } else {
            kdialog.arg(".");
        }
        kdialog.args(["--title", title]);
        if let Ok(out) = kdialog.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                return (!s.is_empty()).then(|| PathBuf::from(s));
            }
            return None;
        }
        None
    }
}

fn open_external_url(url: &str) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(url).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_nav_tracks_focus_actions_and_horizontal_group_steps() {
        let mut nav = RowNav::new(1, true, true, false, true, true);
        let s0 = nav.slot();
        let s1 = nav.slot();
        let s2 = nav.slot();
        assert_eq!(nav.count, 3);
        assert!(!s0.highlight && !s0.activate && !s0.right);
        assert!(s1.highlight && s1.should_scroll && s1.activate && s1.right);
        assert!(!s2.highlight);

        nav.horizontal_step(s0, false, true);
        nav.horizontal_step(s1, true, true);
        nav.horizontal_step(s2, true, false);
        let mut focus = 1usize;
        assert!(nav.apply_horizontal_jump(&mut focus, nav.count));
        assert_eq!(focus, 2);
    }

    #[test]
    fn cycle_option_wraps_both_directions() {
        let choices = [0u8, 1, 2, 3];
        let mut val = 0u8;
        assert!(cycle_option(&mut val, &choices, -1));
        assert_eq!(val, 3);
        assert!(cycle_option(&mut val, &choices, 1));
        assert_eq!(val, 0);
        assert!(!cycle_option(&mut val, &choices, 0));
    }

    #[test]
    fn step_f32_clamps_and_avoids_float_drift() {
        let mut v = 0.90f32;
        step_f32(&mut v, 0.05, 0.50, 1.00);
        assert_eq!(v, 0.95);
        step_f32(&mut v, 0.05, 0.50, 1.00);
        assert_eq!(v, 1.00);
        step_f32(&mut v, 0.05, 0.50, 1.00);
        assert_eq!(v, 1.00);
        step_f32(&mut v, -1.00, 0.50, 1.00);
        assert_eq!(v, 0.50);
    }
}
