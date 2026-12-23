//! Level browser: the game's levels in their order, what each one holds (its
//! scene graph: worlds, sectors, characters, static geometry), and the details
//! of any object in it. It grows into the debug menu's level select once
//! levels can be played.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{RichText, Vec2};
use r3_data::level::memory::FileId;
use r3_data::level::scene::{Node, NodeId, NodeKind};
use r3_data::level::Level;

use super::theme::*;
use crate::data::GameData;

struct Loaded {
    name: String,
    result: Result<Level, String>,
    took: Duration,
}

pub struct LevelBrowser {
    dir: PathBuf,
    levels: Vec<String>,
    filter: String,
    node_filter: String,
    loaded: Option<Loaded>,
    selected: Option<NodeId>,
    /// Scroll the tree to the selected node once.
    reveal: bool,
}

impl LevelBrowser {
    pub fn new(data: &GameData) -> Self {
        Self {
            dir: data.dir.clone(),
            levels: data.levels.clone(),
            filter: String::new(),
            node_filter: String::new(),
            loaded: None,
            selected: None,
            reveal: false,
        }
    }

    /// Loads a level by name (any case), and with `level/object` selects
    /// the first object of that name.
    pub fn select(&mut self, what: &str) {
        let (name, object) = what.split_once('/').map_or((what, None), |(l, o)| (l, Some(o)));
        if let Some(level) = self.levels.iter().find(|l| l.eq_ignore_ascii_case(name)).cloned() {
            self.load(&level);
        }
        if let (Some(object), Some(Loaded { result: Ok(level), .. })) = (object, &self.loaded) {
            self.selected = (0..level.scene.nodes.len()).find(|&id| node_title(level, id).eq_ignore_ascii_case(object));
            self.reveal = true;
        }
    }

    fn load(&mut self, name: &str) {
        let start = Instant::now();
        let result = Level::load(&self.dir, name).map_err(|e| e.to_string());
        if let Err(e) = &result {
            log::warn!("{name}: {e}");
        }
        self.loaded = Some(Loaded { name: name.to_owned(), result, took: start.elapsed() });
        self.selected = None;
    }

    /// Returns a level to show in 3D, when asked for.
    pub fn show(&mut self, ui: &mut egui::Ui) -> Option<String> {
        let mut view = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Levels").font(display(40.0)));
            ui.add_space(24.0);
            ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter levels").desired_width(200.0));
            if let Some(Loaded { name, result: Ok(_), .. }) = &self.loaded {
                ui.add_space(16.0);
                if primary_button(ui, "View in 3D").clicked() {
                    view = Some(name.clone());
                }
            }
        });
        let note = match &self.loaded {
            Some(Loaded { name, result: Ok(_), took }) => (
                format!("{name} loaded in {} ms — open in 3D to fly around freely, or press P inside to play in sandbox mode (campaign saves untouched).", took.as_millis()),
                LILAC,
            ),
            Some(Loaded { name, result: Err(e), .. }) => (format!("{name} could not be loaded: {e}"), BERRY),
            None => ("Select any stage to inspect its scene graph or open it in 3D sandbox mode.".to_owned(), LILAC),
        };
        ui.label(RichText::new(note.0).color(note.1).font(body(14.0)));
        ui.add_space(8.0);

        // three columns: levels | scene graph | details
        let area = ui.available_rect_before_wrap();
        let (list_w, detail_w, gap) = (200.0, 400.0, 24.0);
        let list = egui::Rect::from_min_size(area.min, Vec2::new(list_w, area.height()));
        let tree = egui::Rect::from_min_max(egui::pos2(list.max.x + gap, area.min.y), egui::pos2(area.max.x - detail_w - gap, area.max.y));
        let detail = egui::Rect::from_min_max(egui::pos2(tree.max.x + gap, area.min.y), area.max);
        let column = |r: egui::Rect| egui::UiBuilder::new().max_rect(r).layout(egui::Layout::top_down(egui::Align::Min));

        ui.scope_builder(column(list), |ui| self.level_list(ui, list_w));
        ui.scope_builder(column(tree), |ui| self.tree(ui));
        ui.scope_builder(column(detail), |ui| self.detail(ui));
        ui.advance_cursor_after_rect(area);
        view
    }

    fn level_list(&mut self, ui: &mut egui::Ui, width: f32) {
        let filter = self.filter.to_lowercase();
        let current = self.loaded.as_ref().map(|l| l.name.clone());
        let mut clicked = None;
        egui::ScrollArea::vertical().id_salt("levels").show(ui, |ui| {
            ui.set_width(width - 12.0);
            compact(ui);
            ui.label(RichText::new(format!("In the game's order · {}", self.levels.len())).font(semibold(15.0)).color(LILAC));
            for name in self.levels.iter().filter(|n| filter.is_empty() || n.to_lowercase().contains(&filter)) {
                let active = current.as_deref() == Some(name.as_str());
                let text = RichText::new(name).color(if active { ACCENT } else { MIST });
                if ui.add(egui::Button::new(text).frame(false)).clicked() && !active {
                    clicked = Some(name.clone());
                }
            }
        });
        if let Some(name) = clicked {
            self.load(&name);
        }
    }

    fn tree(&mut self, ui: &mut egui::Ui) {
        let Some(Loaded { result: Ok(level), .. }) = &self.loaded else { return };
        let scene = &level.scene;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Scene").font(semibold(22.0)));
            ui.add_space(12.0);
            ui.add(egui::TextEdit::singleline(&mut self.node_filter).hint_text("Find objects").desired_width(220.0));
        });
        ui.add_space(6.0);
        let mut select = None;
        let filter = self.node_filter.to_lowercase();
        let reveal = std::mem::take(&mut self.reveal);
        let path_to_selected: Vec<NodeId> = self.selected.map(|s| ancestors(scene, s)).unwrap_or_default();
        egui::ScrollArea::both().id_salt(("scene", &level.name)).auto_shrink([false, false]).show(ui, |ui| {
            compact(ui);
            if !filter.is_empty() {
                // a flat list of matches
                let mut any = false;
                for (id, node) in scene.nodes.iter().enumerate() {
                    if node.title().to_lowercase().contains(&filter) {
                        any = true;
                        if node_row(ui, level, id, self.selected == Some(id), reveal) {
                            select = Some(id);
                        }
                    }
                }
                if !any {
                    ui.label(RichText::new("Nothing by that name.").color(LILAC));
                }
                return;
            }
            let r = scene.roots;
            let tops = [r.actual_world, r.transit_dynamic_world, r.dynamic_world, r.inactive_dynamic_world, r.father_sector];
            let mut shown = Vec::new();
            for root in tops.into_iter().flatten() {
                if scene.nodes[root].parent.is_none() && !shown.contains(&root) {
                    shown.push(root);
                    subtree(ui, level, root, 0, self.selected, &path_to_selected, reveal, &mut select);
                }
            }
        });
        if let Some(id) = select {
            self.selected = Some(id);
        }
    }

    fn detail(&mut self, ui: &mut egui::Ui) {
        let Some(Loaded { result: Ok(level), .. }) = &self.loaded else { return };
        egui::ScrollArea::vertical().id_salt("level detail").show(ui, |ui| {
            ui.set_width(ui.available_width());
            match self.selected {
                Some(id) => {
                    if let Some(parent) = node_detail(ui, level, id) {
                        self.selected = Some(parent);
                        self.reveal = true;
                    }
                }
                None => level_summary(ui, level),
            }
        });
    }
}

/// Tighter rows for long lists.
fn compact(ui: &mut egui::Ui) {
    ui.spacing_mut().item_spacing.y = 1.0;
    ui.spacing_mut().button_padding.y = 1.0;
    ui.spacing_mut().interact_size.y = 22.0;
}

/// Names for the roots the level header points at.
fn root_label(level: &Level, id: NodeId) -> Option<&'static str> {
    let r = level.scene.roots;
    [
        (r.actual_world, "Actual world"),
        (r.dynamic_world, "Dynamic world · active characters"),
        (r.inactive_dynamic_world, "Inactive dynamic world"),
        (r.transit_dynamic_world, "Characters from the fix"),
        (r.father_sector, "Father sector · static geometry by sector"),
    ]
    .into_iter()
    .find(|(n, _)| *n == Some(id))
    .map(|(_, label)| label)
}

fn node_title(level: &Level, id: NodeId) -> String {
    if let Some(label) = root_label(level, id) {
        return label.to_owned();
    }
    let node = &level.scene.nodes[id];
    let title = node.title();
    // unnamed nodes (sectors, most worlds) are numbered within their parent
    match node.parent {
        Some(p) if title == node.kind.label() => {
            let n = level.scene.nodes[p].children.iter().position(|&c| c == id).map_or(0, |i| i + 1);
            format!("{title} {n}")
        }
        _ => title,
    }
}

/// A short tag after the title: the type, and the family for characters.
fn node_tag(node: &Node) -> String {
    match (&node.kind, &node.character) {
        (NodeKind::Character, Some(c)) => match &c.family {
            Some(f) => format!("character · {f}"),
            None => "character".to_owned(),
        },
        (NodeKind::World | NodeKind::Sector, _) => String::new(),
        (kind, _) => kind.label().to_lowercase(),
    }
}

/// One selectable row; returns whether it was clicked.
fn node_row(ui: &mut egui::Ui, level: &Level, id: NodeId, selected: bool, reveal: bool) -> bool {
    let node = &level.scene.nodes[id];
    let title = node_title(level, id);
    let color = if selected {
        ACCENT
    } else if node.is_hidden() {
        LILAC
    } else {
        MIST
    };
    let mut clicked = false;
    ui.horizontal(|ui| {
        let r = ui.add(egui::Button::new(RichText::new(title).color(color)).frame(false));
        if selected && reveal {
            r.scroll_to_me(Some(egui::Align::Center));
        }
        clicked = r.clicked();
        let tag = node_tag(node);
        if !tag.is_empty() {
            ui.label(RichText::new(tag).color(LILAC).font(body(13.0)));
        }
    });
    clicked
}

#[allow(clippy::too_many_arguments)]
fn subtree(
    ui: &mut egui::Ui,
    level: &Level,
    id: NodeId,
    depth: usize,
    selected: Option<NodeId>,
    path: &[NodeId],
    reveal: bool,
    select: &mut Option<NodeId>,
) {
    let node = &level.scene.nodes[id];
    if node.children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().icon_width + ui.spacing().icon_spacing);
            if node_row(ui, level, id, selected == Some(id), reveal) {
                *select = Some(id);
            }
        });
        return;
    }
    let key = ui.make_persistent_id(("node", &level.name, id));
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), key, depth < 2);
    if reveal && path.contains(&id) {
        state.set_open(true);
    }
    state
        .show_header(ui, |ui| {
            if node_row(ui, level, id, selected == Some(id), reveal) {
                *select = Some(id);
            }
            ui.label(RichText::new(node.children.len().to_string()).color(LILAC.gamma_multiply(0.8)).font(body(13.0)));
        })
        .body(|ui| {
            for &child in &node.children {
                subtree(ui, level, child, depth + 1, selected, path, reveal, select);
            }
        });
}

fn ancestors(scene: &r3_data::level::scene::Scene, id: NodeId) -> Vec<NodeId> {
    let mut out = Vec::new();
    let mut at = scene.nodes[id].parent;
    while let Some(p) = at {
        if out.contains(&p) {
            break;
        }
        out.push(p);
        at = scene.nodes[p].parent;
    }
    out
}

fn fact(ui: &mut egui::Ui, label: &str, value: impl Into<String>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).color(LILAC));
        ui.label(value.into());
    });
}

/// Details of one object; returns the parent when its link was clicked.
fn node_detail(ui: &mut egui::Ui, level: &Level, id: NodeId) -> Option<NodeId> {
    let node = &level.scene.nodes[id];
    let mut go_parent = None;
    ui.label(RichText::new(node_title(level, id)).font(display(30.0)));
    ui.label(RichText::new(node.kind.label()).color(ACCENT).font(semibold(16.0)));
    ui.add_space(10.0);
    if let Some(c) = &node.character {
        let name = |n: &Option<String>| n.clone().unwrap_or_else(|| "—".to_owned());
        fact(ui, "Family", name(&c.family));
        fact(ui, "Model", name(&c.model));
        fact(ui, "Instance", name(&c.instance));
        if let Some(f) = level.families.iter().find(|f| f.index == c.family_index) {
            fact(ui, "Family states", f.states.to_string());
            fact(ui, "Animation bank", f.animation_bank.to_string());
        }
        fact(ui, "Behaviour (AI)", if c.brain.is_some() { "yes" } else { "none" });
        fact(ui, "Physics", if c.dynamics.is_some() { "yes" } else { "none" });
    }
    if let Some(name) = node.name.as_ref().filter(|n| !n.is_empty()) {
        fact(ui, "Name", name.clone());
    }
    if let Some(t) = node.transform {
        let [x, y, z] = t.position();
        fact(ui, "Position", format!("{x:.2}, {y:.2}, {z:.2}"));
    }
    // characters from the fix get their place from the level
    if let Some((_, t)) = level.header.fix_character_placements.iter().find(|(p, _)| *p == node.at) {
        let [x, y, z] = t.position();
        fact(ui, "Placed in this level at", format!("{x:.2}, {y:.2}, {z:.2}"));
    }
    if node.is_hidden() {
        fact(ui, "Visibility", "hidden");
    }
    fact(ui, "Children", node.children.len().to_string());
    ui.add_space(10.0);
    if let Some(p) = node.parent {
        ui.horizontal(|ui| {
            ui.label(RichText::new("In").color(LILAC));
            if ui.link(node_title(level, p)).clicked() {
                go_parent = Some(p);
            }
        });
    }
    ui.add_space(14.0);
    ui.label(RichText::new("For engine work").font(semibold(15.0)).color(LILAC));
    fact(ui, "Node", node.at.to_string());
    if let Some(d) = node.data {
        fact(ui, "Data", d.to_string());
    }
    fact(ui, "Flags", format!("{:#010x}", node.flags));
    go_parent
}

fn level_summary(ui: &mut egui::Ui, level: &Level) {
    let scene = &level.scene;
    ui.label(RichText::new(&level.name).font(display(34.0)));
    ui.label(RichText::new(format!("Built {}", level.header.timestamp)).color(LILAC).font(body(14.0)));
    ui.add_space(12.0);
    let geometry = scene.count(NodeKind::Ipo) + scene.count(NodeKind::Ipo2);
    let sectors = scene.roots.father_sector.map_or(0, |f| scene.nodes[f].children.len());
    fact(ui, "Sectors", sectors.to_string());
    fact(ui, "Characters", scene.count(NodeKind::Character).to_string());
    fact(ui, "Static geometry", geometry.to_string());
    fact(ui, "Families", level.families.len().to_string());
    fact(ui, "Textures", format!("{} ({} from the fix)", level.textures().count(), level.fix.textures.iter().flatten().count()));
    let transit = if level.memory.has(FileId::Transit) { "yes" } else { "no (a level of its own)" };
    fact(ui, "Carries over from the previous level", transit);
    ui.add_space(16.0);
    ui.label(RichText::new("Families").font(semibold(18.0)));
    ui.label(RichText::new("The kinds of character in this level, with their number of states.").color(LILAC).font(body(14.0)));
    ui.add_space(4.0);
    for f in &level.families {
        ui.horizontal(|ui| {
            ui.label(f.name.clone().unwrap_or_else(|| format!("#{}", f.index)));
            ui.label(RichText::new(format!("{} states", f.states)).color(LILAC).font(body(13.0)));
        });
    }
}
