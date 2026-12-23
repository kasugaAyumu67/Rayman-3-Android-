//! Game flow, persistent save state (`SAV2_*`, `R3*Score`/`R3*NbCage`),
//! level transitions (`ChangeMap`, `Begin2DMenu*`), and on-screen HUD text
//! (`JffTxt_*`, `IntToText`, `FloatToText`, `FormateTexte*`).

use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use r3_data::level::ai::{Ai, NodeKind, Tree};

use crate::campaign;

use crate::effects::{CineComboHud, HudSprite, ScorePopup};
use crate::interp::Cx;
use crate::value::Value;
use crate::world::{ActorId, World};

/// Text horizontal alignment parsed from Rayman 3's `\jl` / `\jc` / `\jr` markup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// An on-screen text entry displayed by `JffTxt_Affiche` / `JffTxt_AffichePadInitPause`.
#[derive(Debug, Clone, PartialEq)]
pub struct HudText {
    pub slot: i32,
    /// Position in Rayman 3's `0..1000` screen coordinate space (`x`, `y`).
    pub pos: [f32; 2],
    /// Font size hint (`pos.z`, typically `10.0`).
    pub size: f32,
    /// Cleaned display text (markup tags stripped, `°/.` converted to `%`).
    pub text: String,
    pub align: TextAlign,
    /// Opacity (`0.0..=1.0`).
    pub alpha: f32,
    /// RGB colour (`0..=255`).
    pub color: [u8; 3],
    /// Remaining lifetime in seconds (refreshed each tick `JffTxt_Affiche` runs).
    pub ttl: f32,
}

/// Menu transition requested by a level script (`Begin2DMenu*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuRequest {
    Main,
    Start,
    Photo,
    Bonus,
    BonusExit,
}

/// Persistent campaign & progression state carried across levels and saved to
/// disk (`~/.local/share/remaster-havoc/saves/slot_N.toml`).
#[derive(Debug, Clone, PartialEq)]
pub struct SaveState {
    /// Named integer variables (`SAV2_SetValue` / `SAV2_GetValue`), e.g.
    /// `"save current life"`, `"save max life"`.
    pub scalars: BTreeMap<String, i32>,
    /// Named integer arrays (`SAV2_SetValueIndex` / `SAV2_GetValueIndex`), e.g.
    /// `"global save"`.
    pub arrays: BTreeMap<String, Vec<i32>>,
    /// Chapter scores (`R3SetScore(env, val)`): `0` = total, `1..=9` = worlds.
    pub scores: [i32; 16],
    /// Freed cages (`R3SetNbCage(env, val)`): `0` = total, `1..=9` = worlds.
    pub cages: [i32; 16],
    /// Current world / environment number (`R3SetCurrentEnvNumber`).
    pub current_env: i32,
    /// Unlocked cinematics & bonus games (`R3SetNbCineOpen`, `R3SetNbBonusOpen`).
    pub cine_open: i32,
    pub bonus_open: i32,
    pub end_of_game: bool,
    pub auto_save_enabled: bool,
    /// Last active campaign level name for Continue.
    pub last_level: Option<String>,
    /// Furthest campaign stage ever reached in this save slot (never regresses on replay).
    pub furthest_level: Option<String>,
    /// Normalized lowercase campaign stage IDs completed via normal progression.
    pub completed_levels: BTreeSet<String>,
    /// Normalized lowercase campaign stage IDs unlocked for play/replay.
    pub unlocked_levels: BTreeSet<String>,
    /// Accumulated active campaign play time in seconds.
    pub play_time_secs: f64,
    /// Unix timestamp (seconds since epoch) when this slot was last saved.
    pub updated_epoch_secs: u64,
    /// Set whenever scripts mutate save state or call `SAV2_AutoSaveOnDisk`.
    pub dirty: bool,
}

impl Default for SaveState {
    fn default() -> Self {
        Self {
            scalars: BTreeMap::new(),
            arrays: BTreeMap::new(),
            scores: [0; 16],
            cages: [0; 16],
            current_env: 1,
            cine_open: 0,
            bonus_open: 0,
            end_of_game: false,
            auto_save_enabled: true,
            last_level: None,
            furthest_level: None,
            completed_levels: BTreeSet::new(),
            unlocked_levels: BTreeSet::new(),
            play_time_secs: 0.0,
            updated_epoch_secs: 0,
            dirty: false,
        }
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl SaveState {
    /// Creates a fresh campaign save starting at `intro_10` (The Fairy Council).
    pub fn new_campaign() -> Self {
        let mut s = Self::default();
        s.record_stage_entered(campaign::CAMPAIGN_START_LEVEL, false);
        s.updated_epoch_secs = now_epoch_secs();
        s.dirty = false;
        s
    }

    pub fn touch_timestamp(&mut self) {
        self.updated_epoch_secs = now_epoch_secs();
    }

    pub fn total_score(&self) -> i32 {
        let sum: i32 = self.scores[1..=9].iter().sum();
        self.scores[0].max(sum)
    }

    pub fn total_cages(&self) -> i32 {
        let sum: i32 = self.cages[1..=9].iter().sum();
        self.cages[0].max(sum)
    }

    pub fn current_env_score(&self) -> i32 {
        usize::try_from(self.current_env)
            .ok()
            .and_then(|i| self.scores.get(i).copied())
            .unwrap_or(0)
    }

    pub fn current_env_cages(&self) -> i32 {
        usize::try_from(self.current_env)
            .ok()
            .and_then(|i| self.cages.get(i).copied())
            .unwrap_or(0)
    }

    pub fn world_score(&self, env: u8) -> i32 {
        self.scores.get(env as usize).copied().unwrap_or(0)
    }

    pub fn world_cages(&self, env: u8) -> i32 {
        self.cages.get(env as usize).copied().unwrap_or(0)
    }

    /// Global campaign index (`0..`) of the furthest stage reached, or `None` if untouched.
    pub fn furthest_campaign_index(&self) -> Option<usize> {
        let mut best = self
            .furthest_level
            .as_deref()
            .and_then(campaign::find_stage)
            .map(|(i, _, _)| i);
        if let Some(last) = self.last_level.as_deref().and_then(campaign::find_stage) {
            best = Some(best.map_or(last.0, |b| b.max(last.0)));
        }
        for id in &self.unlocked_levels {
            if let Some((i, _, _)) = campaign::find_stage(id) {
                best = Some(best.map_or(i, |b| b.max(i)));
            }
        }
        if self.end_of_game {
            let last_idx = campaign::all_stages().count().saturating_sub(1);
            best = Some(best.map_or(last_idx, |b| b.max(last_idx)));
        }
        best
    }

    /// Highest world environment (`1..=9`) unlocked in this save.
    pub fn furthest_env(&self) -> u8 {
        if self.end_of_game {
            return 9;
        }
        let from_stage = self
            .furthest_campaign_index()
            .and_then(|idx| campaign::all_stages().nth(idx))
            .map_or(1, |s| s.env);
        let from_env = u8::try_from(self.current_env.clamp(1, 9)).unwrap_or(1);
        from_stage.max(from_env)
    }

    /// Best playable stage to resume when clicking "Continue".
    pub fn continue_level(&self) -> String {
        if let Some(last) = &self.last_level {
            if let Some((_, _, st)) = campaign::find_stage(last) {
                if st.playable {
                    return st.id.to_owned();
                }
            }
        }
        if let Some(furthest) = &self.furthest_level {
            if let Some((_, _, st)) = campaign::find_stage(furthest) {
                if st.playable {
                    return st.id.to_owned();
                }
            }
        }
        if self.end_of_game {
            return "lept_15".to_owned();
        }
        campaign::CAMPAIGN_START_LEVEL.to_owned()
    }

    /// Returns whether a campaign stage is unlocked in this save slot.
    pub fn is_stage_unlocked(&self, level: &str) -> bool {
        let lower = level.trim().to_ascii_lowercase();
        if self.end_of_game {
            return campaign::find_stage(&lower).is_some();
        }
        if self.unlocked_levels.contains(&lower) {
            return true;
        }
        if let (Some((idx, _, _)), Some(furthest)) = (campaign::find_stage(&lower), self.furthest_campaign_index()) {
            return idx <= furthest;
        }
        lower == campaign::CAMPAIGN_START_LEVEL
    }

    /// Returns whether a world (`1..=9`) is unlocked in this save slot.
    pub fn is_world_unlocked(&self, env: u8) -> bool {
        if env <= 1 || self.end_of_game {
            return true;
        }
        campaign::world_by_env(env)
            .is_some_and(|w| self.is_stage_unlocked(w.first_stage().id))
    }

    /// Returns `(completed_playable, total_playable)` stages in world `env`.
    pub fn world_progress(&self, env: u8) -> (usize, usize) {
        let Some(world) = campaign::world_by_env(env) else {
            return (0, 0);
        };
        let total = world.playable_count();
        if self.end_of_game {
            return (total, total);
        }
        let done = world
            .stages
            .iter()
            .filter(|s| s.playable && self.completed_levels.contains(s.id))
            .count();
        (done, total)
    }

    /// Overall campaign completion fraction (`0.0..=1.0`).
    pub fn completion_fraction(&self) -> f32 {
        if self.end_of_game {
            return 1.0;
        }
        let total = campaign::playable_stage_count().max(1);
        let done = campaign::all_stages()
            .filter(|s| s.playable && self.completed_levels.contains(s.id))
            .count();
        (done as f32 / total as f32).clamp(0.0, 1.0)
    }

    /// Records entering `level` in campaign mode. Unlocks all stages up to
    /// `level` and advances `furthest_level` monotonically. When `is_revisit`
    /// is true, `last_level` is preserved so replaying an earlier world does
    /// not overwrite the player's Continue checkpoint.
    pub fn record_stage_entered(&mut self, level: &str, is_revisit: bool) {
        let lower = level.trim().to_ascii_lowercase();
        let Some((idx, _, stage)) = campaign::find_stage(&lower) else {
            return;
        };
        if !is_revisit && stage.playable {
            self.last_level = Some(stage.id.to_owned());
        }
        let prev_furthest = self.furthest_campaign_index();
        if prev_furthest.is_none_or(|f| idx >= f) {
            self.furthest_level = Some(stage.id.to_owned());
            self.current_env = i32::from(stage.env);
        }
        for (i, st) in campaign::all_stages().enumerate() {
            if i <= idx {
                self.unlocked_levels.insert(st.id.to_owned());
            }
        }
        if matches!(stage.id, "staff" | "endgame") {
            self.end_of_game = true;
            for st in campaign::all_stages() {
                self.unlocked_levels.insert(st.id.to_owned());
                if st.playable {
                    self.completed_levels.insert(st.id.to_owned());
                }
            }
        }
    }

    /// Records completing `from_level` via a script transition to `next_level`.
    pub fn record_stage_completed(&mut self, from_level: &str, next_level: Option<&str>, is_revisit: bool) {
        let from_lower = from_level.trim().to_ascii_lowercase();
        if let Some((idx, _, st)) = campaign::find_stage(&from_lower) {
            self.completed_levels.insert(st.id.to_owned());
            self.unlocked_levels.insert(st.id.to_owned());
            // Ensure all preceding stages are also marked unlocked.
            for (i, prev) in campaign::all_stages().enumerate() {
                if i <= idx {
                    self.unlocked_levels.insert(prev.id.to_owned());
                }
            }
            if st.id == "lept_15" || st.id == "staff" || st.id == "endgame" {
                self.end_of_game = true;
                for all in campaign::all_stages() {
                    self.unlocked_levels.insert(all.id.to_owned());
                    if all.playable {
                        self.completed_levels.insert(all.id.to_owned());
                    }
                }
            }
        }
        if let Some(next) = next_level {
            let next_lower = next.trim().to_ascii_lowercase();
            if matches!(next_lower.as_str(), "staff" | "endgame") {
                self.end_of_game = true;
            }
            self.record_stage_entered(&next_lower, is_revisit);
        }
    }

    /// Repairs/upgrades legacy saves that only stored `last_level`, `scores`,
    /// `cages`, or `"global save"` bitfields so `furthest_level`,
    /// `unlocked_levels`, and `completed_levels` are always consistent.
    pub fn normalize_progression(&mut self) {
        let has_any = self.last_level.is_some()
            || self.furthest_level.is_some()
            || !self.unlocked_levels.is_empty()
            || !self.completed_levels.is_empty()
            || self.total_score() > 0
            || self.total_cages() > 0
            || self.end_of_game
            || !self.scalars.is_empty()
            || !self.arrays.is_empty();
        if !has_any {
            return;
        }
        self.unlocked_levels.insert(campaign::CAMPAIGN_START_LEVEL.to_owned());
        // Check `"global save"` world-entry bits (101..=109) and non-zero world scores/cages.
        let mut highest_env = u8::try_from(self.current_env.clamp(1, 9)).unwrap_or(1);
        for env in 1u8..=9 {
            if self.scores[env as usize] > 0 || self.cages[env as usize] > 0 {
                highest_env = highest_env.max(env);
            }
            if let Some(words) = self.arrays.get("global save") {
                let bit_idx = 100 + env as usize;
                let (w, b) = (bit_idx / 32, bit_idx % 32);
                if words.get(w).is_some_and(|&v| ((v as u32) >> b) & 1 != 0) {
                    highest_env = highest_env.max(env);
                }
            }
        }
        if let Some(world) = campaign::world_by_env(highest_env) {
            if let Some((idx, _, _)) = campaign::find_stage(world.first_stage().id) {
                for (i, st) in campaign::all_stages().enumerate() {
                    if i <= idx {
                        self.unlocked_levels.insert(st.id.to_owned());
                    }
                    if i < idx && st.playable && self.completed_levels.is_empty() {
                        self.completed_levels.insert(st.id.to_owned());
                    }
                }
            }
        }
        if let Some(last) = self.last_level.clone() {
            if let Some((idx, _, st)) = campaign::find_stage(&last) {
                self.last_level = Some(st.id.to_owned());
                for (i, prev) in campaign::all_stages().enumerate() {
                    if i <= idx {
                        self.unlocked_levels.insert(prev.id.to_owned());
                    }
                    if i < idx && prev.playable {
                        self.completed_levels.insert(prev.id.to_owned());
                    }
                }
            }
        }
        if let Some(f_idx) = self.furthest_campaign_index() {
            if let Some(st) = campaign::all_stages().nth(f_idx) {
                self.furthest_level = Some(st.id.to_owned());
                self.current_env = i32::from(st.env);
                for (i, prev) in campaign::all_stages().enumerate() {
                    if i <= f_idx {
                        self.unlocked_levels.insert(prev.id.to_owned());
                    }
                }
            }
        }
        if self.end_of_game {
            for st in campaign::all_stages() {
                self.unlocked_levels.insert(st.id.to_owned());
                if st.playable {
                    self.completed_levels.insert(st.id.to_owned());
                }
            }
        }
    }
}

/// Live HUD snapshot extracted from [`World`] each frame for the viewer.
#[derive(Debug, Clone, Default)]
pub struct HudSnapshot {
    pub hp: i32,
    pub hp_max: i32,
    /// True while `GlobalActorModel.rule[8]` is animating Rayman's lifebar
    /// extension after completing a 6-cage circle (`+10` max HP).
    pub hp_extending: bool,
    pub score_total: i32,
    pub score_level: i32,
    pub combo_points: i32,
    pub combo_active: bool,
    pub combo_fill: f32,
    pub cages_total: i32,
    pub cages_level: i32,
    /// Active Laser-Washing Powder powerup (`0` Heavy Metal Fist, `1` Throttle Copter,
    /// `2` LockJaw, `3` Shock Rocket, `4` Vortex), or `None` when inactive.
    pub powerup_kind: Option<u8>,
    /// Remaining powerup duration in seconds.
    pub powerup_remaining_secs: f32,
    /// Fill fraction (`0.0..=1.0`) for the powerup timer bar.
    pub powerup_fill: f32,
    pub target_name: Option<String>,
    pub target_hp: i32,
    pub target_hp_max: i32,
    pub texts: Vec<HudText>,
    pub sprites: Vec<HudSprite>,
    pub score_popups: Vec<ScorePopup>,
    pub cine_combo_hud: Option<CineComboHud>,
    /// Minigame timer/progress gauge (`LaunchAGO(5606)` from `ZHT_BonusInterface`),
    /// normalized fill `0.0..=1.0` when active.
    pub bonus_gauge: Option<f32>,
    /// Live 3D aiming reticle for `Tower_30`'s Armaguiddon rear turret (`Mic_mRazorFly.rule[2]`).
    pub turret_reticle: Option<crate::TurretReticle>,
    pub screen_fade: f32,
}

/// Per-level game flow & HUD text runtime stored inside [`World`].
/// One Bink (`.bik`) video cutscene queued by script `EnqueueVideo(name, skippable, ...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoRequest {
    /// Logical key passed by the script (e.g. `"video3"`).
    pub name: String,
    /// Resolved filename in `<install>/videos/` (e.g. `"menu10.bik"`).
    pub filename: String,
    /// Hint from the script's second argument (`PS2_MagicBox(6002)` replay skip flag).
    pub skippable: bool,
}

#[derive(Debug, Clone)]
pub struct GameFlow {
    pub save: SaveState,
    /// Non-zero (`1..=9`) when replaying a previously unlocked earlier world
    /// (`PS2_MagicBox(6002)`), so `GlobalActorModel` keeps that world's score/cages
    /// intact and returns cleanly to the menu at the end of the world.
    pub revisit_env: i32,
    /// Next level requested by `ChangeMap(name)`.
    pub pending_map: Option<String>,
    /// Reload of the current level requested by `PlayerIsDead` / `PlayerIsDeadWithPlacement`
    /// (both campaign Rayman death respawn and minigame win/lose reset).
    pub reload_requested: bool,
    /// 2D menu transition requested by `Begin2DMenu*`.
    pub menu_request: Option<MenuRequest>,
    pub play_video_after_level: bool,
    /// Immediate inline video playback requested by `PlayVideo()`.
    pub play_video_now: bool,
    /// Bink videos queued by `EnqueueVideo(name, ...)`.
    pub queued_videos: Vec<VideoRequest>,
    /// Active on-screen `JffTxt` slots.
    pub texts: BTreeMap<i32, HudText>,
    /// Per-slot text RGB colours (`JffTxt_SetColor`).
    pub text_colors: BTreeMap<i32, [u8; 3]>,
    pub default_text_color: [u8; 3],
    /// Per-slot fade targets (`JffTxt_DoFadeIn` / `JffTxt_DoFadeOut`).
    pub(crate) fade_targets: BTreeMap<i32, f32>,
}

impl Default for GameFlow {
    fn default() -> Self {
        Self {
            save: SaveState::default(),
            revisit_env: 0,
            pending_map: None,
            reload_requested: false,
            menu_request: None,
            play_video_after_level: false,
            play_video_now: false,
            queued_videos: Vec::new(),
            texts: BTreeMap::new(),
            text_colors: BTreeMap::new(),
            default_text_color: [255, 255, 255],
            fade_targets: BTreeMap::new(),
        }
    }
}

impl GameFlow {
    pub(crate) fn tick(&mut self, dt: f32) {
        let mut remove = Vec::new();
        for (&slot, text) in &mut self.texts {
            if text.ttl.is_finite() {
                text.ttl -= dt;
            }
            if let Some(&target) = self.fade_targets.get(&slot) {
                let speed = 2.5 * dt;
                if text.alpha < target {
                    text.alpha = (text.alpha + speed).min(target);
                } else if text.alpha > target {
                    text.alpha = (text.alpha - speed).max(target);
                }
                if target <= 0.0 && text.alpha <= 0.01 {
                    remove.push(slot);
                }
            }
        }
        self.texts.retain(|slot, t| t.ttl > 0.0 && !remove.contains(slot));
        for slot in remove {
            self.fade_targets.remove(&slot);
        }
    }

    pub fn take_pending_map(&mut self) -> Option<String> {
        self.pending_map.take()
    }

    pub fn take_reload_requested(&mut self) -> bool {
        std::mem::take(&mut self.reload_requested)
    }

    pub fn take_menu_request(&mut self) -> Option<MenuRequest> {
        self.menu_request.take()
    }

    /// Takes queued `.bik` videos to play before loading the next map when
    /// `PlayVideoAfterLevel()` was requested by scripts (e.g. Doctor Otto
    /// `menu10.bik` between `menu_10` and `sk8_10`).
    pub fn take_videos_for_transition(&mut self) -> Vec<VideoRequest> {
        if std::mem::take(&mut self.play_video_after_level) {
            std::mem::take(&mut self.queued_videos)
        } else {
            self.queued_videos.clear();
            Vec::new()
        }
    }

    /// Takes queued `.bik` videos requested for immediate playback (`PlayVideo()`).
    pub fn take_inline_videos(&mut self) -> Vec<VideoRequest> {
        if std::mem::take(&mut self.play_video_now) {
            std::mem::take(&mut self.queued_videos)
        } else {
            Vec::new()
        }
    }
}

/// Strip Rayman 3 `JffTxt` markup commands (`\jc`, `\jl`, `\jr`, `/o...`,
/// `\c...`, etc.) and normalize French percent glyph `°/.` -> `%`.
pub fn clean_game_text(raw: &str) -> (String, TextAlign) {
    let mut align = TextAlign::Left;
    let s = raw.replace("°/.", "%");
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            match next {
                b'j' if i + 2 < bytes.len() => {
                    match bytes[i + 2] {
                        b'c' | b'C' => align = TextAlign::Center,
                        b'r' | b'R' => align = TextAlign::Right,
                        b'l' | b'L' => align = TextAlign::Left,
                        _ => {}
                    }
                    i += 3;
                    continue;
                }
                b'n' | b'l' => {
                    out.push('\n');
                    i += 2;
                    continue;
                }
                // Button/icon glyph escape like `\z306:` -> skip until `:`.
                b'z' | b'Z' => {
                    i += 2;
                    while i < bytes.len() && bytes[i] != b':' && bytes[i] != b' ' {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b':' {
                        i += 1;
                    }
                    continue;
                }
                // Color / font / icon escape like `\c...` or `\o...`: skip tag + 1 arg char.
                b'c' | b'C' | b'f' | b'F' | b'o' | b'O' => {
                    i += 2;
                    while i < bytes.len() && bytes[i].is_ascii_alphanumeric() && (i < bytes.len()) {
                        // Most color escapes are 1–3 chars or `:`; stop at space or backslash.
                        if bytes[i] == b' ' {
                            break;
                        }
                        i += 1;
                        if out.len() > s.len() {
                            break;
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }
        if bytes[i] == b'/' && i + 2 < bytes.len() && matches!(bytes[i + 1], b'o' | b'O' | b'c' | b'C') && bytes[i + 2] == b':' {
            // Skip `/o:...` or `/c:...` until next space or `/` or end.
            i += 3;
            while i < bytes.len() && !matches!(bytes[i], b' ' | b'/' | b'\\' | b'\n') {
                i += 1;
            }
            continue;
        }
        // Copy UTF-8 character safely.
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out.trim().to_string(), align)
}

/// Format a millisecond duration (`FormateTexteTime`) using CPA placeholders:
/// when `%m` or `%s` is present, `ms` is treated as milliseconds (`%m` minutes,
/// `%s` seconds, `%ii` 2-digit centiseconds); when only `%ii`/`%i`/`%d` is
/// present, `ms` is formatted directly as an integer.
fn format_time_template(fmt: &str, ms: i32) -> String {
    let has_min = fmt.contains("%m");
    let has_sec = fmt.contains("%s");
    if !has_min && !has_sec {
        return format_int_template(fmt, ms);
    }
    let abs = ms.unsigned_abs();
    let total_secs = abs / 1000;
    let mins = total_secs / 60;
    let secs = if has_min { total_secs % 60 } else { total_secs };
    let centis = (abs % 1000) / 10;
    let mut out = fmt.to_owned();
    if has_min {
        out = out.replacen("%m", &mins.to_string(), 1);
    }
    if has_sec {
        let s = if has_min { format!("{secs:02}") } else { secs.to_string() };
        out = out.replacen("%s", &s, 1);
    }
    if out.contains("%ii") {
        out = out.replacen("%ii", &format!("{centis:02}"), 1);
    } else if out.contains("%i") {
        out = out.replacen("%i", &(centis / 10).to_string(), 1);
    }
    out
}

/// Format an integer parameter (`CreateTextWithParamFormat`).
fn format_int_template(fmt: &str, value: i32) -> String {
    if fmt.contains("%ii") {
        fmt.replacen("%ii", &value.to_string(), 1)
    } else if fmt.contains("%i") {
        fmt.replacen("%i", &value.to_string(), 1)
    } else if fmt.contains("%d") {
        fmt.replacen("%d", &value.to_string(), 1)
    } else if fmt.contains("%s") {
        fmt.replacen("%s", &value.to_string(), 1)
    } else {
        format!("{fmt}{value}")
    }
}

impl World {
    /// Load persistent save state into the world (call before the first tick
    /// when transitioning from another level or loading from disk).
    pub fn load_save(&mut self, save: SaveState) {
        self.game_flow.save = save;
    }

    /// Take a snapshot of persistent save state for disk persistence or carry-over.
    pub fn save_state(&self) -> &SaveState {
        &self.game_flow.save
    }

    /// Merges live in-level progress (Rayman's current/max HP, active world score,
    /// freed cages, and `"global save"` bitfield) into `self.game_flow.save` so
    /// manual saves or mid-level exits never lose progress.
    pub fn sync_live_progress_to_save(&mut self) {
        let mut live_env: Option<usize> = None;
        if let Some(g) = self.actors.iter().find(|a| {
            a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel")
        }) {
            if let Some(mind) = &g.mind {
                let hp_max = mind.vars.get(61).map_or(0, Value::int);
                let hp_cur = mind.vars.get(60).map_or(0, Value::int);
                if hp_max > 0 {
                    let prev_max = self.game_flow.save.scalars.get("save max life").copied().unwrap_or(0);
                    self.game_flow.save.scalars.insert("save max life".to_owned(), prev_max.max(hp_max));
                    if hp_cur > 0 {
                        self.game_flow.save.scalars.insert("save current life".to_owned(), hp_cur.min(hp_max.max(prev_max)));
                    }
                }
                let env_num = mind.vars.get(123).map_or(0, Value::int);
                if (1..=9).contains(&env_num) {
                    live_env = Some(env_num as usize);
                }
                let cages_lvl = mind.vars.get(128).map_or(0, Value::int);
                let cages_tot = mind.vars.get(129).map_or(0, Value::int);
                if let Some(e) = live_env {
                    if cages_lvl > self.game_flow.save.cages[e] {
                        self.game_flow.save.cages[e] = cages_lvl;
                    }
                }
                let sum_cages: i32 = self.game_flow.save.cages[1..=9].iter().sum();
                self.game_flow.save.cages[0] = self.game_flow.save.cages[0].max(cages_tot).max(sum_cages);

                // Merge live `"global save"` bitfield (OR-in newly set cage/event bits so
                // freed cages stay freed without ever clearing previously saved bits).
                if let Some(Value::Array(items)) = mind.vars.get(46) {
                    let has_nonzero = items.iter().any(|v| v.int() != 0);
                    if has_nonzero {
                        let dst = self.game_flow.save.arrays.entry("global save".to_owned()).or_default();
                        if dst.len() < items.len() {
                            dst.resize(items.len(), 0);
                        }
                        for (d, src) in dst.iter_mut().zip(items.iter()) {
                            *d |= src.int();
                        }
                    }
                }
            }
        }
        if let Some(grat) = self
            .actors
            .iter()
            .find(|a| a.model.as_deref() == Some("YAM_GenGratificator") || a.name.starts_with("YAM_GenGratificator"))
        {
            if let Some(mind) = &grat.mind {
                let lvl_score = mind.vars.get(36).map_or(0, Value::int);
                if lvl_score > 0 {
                    let env_idx = live_env.unwrap_or_else(|| self.game_flow.save.current_env.clamp(1, 9) as usize);
                    if lvl_score > self.game_flow.save.scores[env_idx] {
                        self.game_flow.save.scores[env_idx] = lvl_score;
                    }
                    let sum_scores: i32 = self.game_flow.save.scores[1..=9].iter().sum();
                    self.game_flow.save.scores[0] = self.game_flow.save.scores[0].max(sum_scores);
                }
            }
        }
    }

    /// Extract HUD state (health, score, cages, target enemy, on-screen texts,
    /// screen fade) for the viewer.
    pub fn hud_snapshot(&self) -> HudSnapshot {
        // Rayman's live HP and max HP are tracked in `"global"` (`GlobalActorModel`)
        // DSG variables: `vars[60]` (`Int_60` = current HP) and `vars[61]` (`Int_61`
        // = max HP, e.g. 40 in wood_10, 60 in knaar_10, up to 110+ after cage upgrades).
        // During `GlobalActorModel.rule[8]` (6-cage lifebar extension animation),
        // `g.hit_points` / `g.hit_points_max` ramp up smoothly by +10 before `Int_60`
        // / `Int_61` are updated at the end of the rule — surface those live growing
        // values and set `hp_extending = true` so the HUD bar extends in real time!
        let mut hp = 0;
        let mut hp_max = 0;
        let mut hp_extending = false;
        let mut live_cages_total = self.game_flow.save.total_cages();
        let mut live_cages_level = self.game_flow.save.current_env_cages();
        if let Some(g) = self.actors.iter().find(|a| {
            a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel")
        }) {
            if let Some(mind) = &g.mind {
                let in_extend_rule = mind
                    .rule
                    .and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|r| !r.reflex && r.index == 8);
                let g_max = mind.vars.get(61).map_or(0, Value::int);
                if in_extend_rule && g.hit_points_max > 0 {
                    hp = g.hit_points.max(0);
                    hp_max = g.hit_points_max;
                    hp_extending = true;
                } else if g_max > 0 {
                    hp = mind.vars.get(60).map_or(g_max, Value::int).max(0);
                    hp_max = g_max;
                }
                let g_cages_total = mind.vars.get(129).map_or(0, Value::int);
                let g_cages_level = mind.vars.get(128).map_or(0, Value::int);
                if g_cages_total > live_cages_total {
                    live_cages_total = g_cages_total;
                }
                if g_cages_level > live_cages_level {
                    live_cages_level = g_cages_level;
                }
            }
        }
        if hp_max <= 0 {
            if let Some((a_hp, a_max)) = self.main_actor.map(|a| (self.actors[a].hit_points, self.actors[a].hit_points_max)) {
                hp = a_hp;
                hp_max = a_max;
            }
        }

        // Read live level score & combo state from `YAM_GenGratificator` if present:
        //   vars[36] (Int_36):     live level score
        //   vars[24] (Float_24):   accumulated pending combo bonus points
        //   vars[25] (Int_25):     combo window duration in ms (6000 for gems, 2000 for combat)
        //   vars[26] (Int_26):     combo window start timestamp (`GetTime()` in ms)
        //   vars[29] (Boolean_29): whether a combo countdown window is currently active
        let mut live_level_score = self.game_flow.save.current_env_score();
        let mut combo_points = 0;
        let mut combo_active = false;
        let mut combo_fill = 0.0;
        if let Some(grat) = self
            .actors
            .iter()
            .find(|a| a.model.as_deref() == Some("YAM_GenGratificator") || a.name.starts_with("YAM_GenGratificator"))
        {
            if let Some(mind) = &grat.mind {
                if let Some(v) = mind.vars.get(36) {
                    let s = v.int();
                    if s > 0 {
                        live_level_score = s;
                    }
                }
                if let Some(v) = mind.vars.get(24) {
                    let c = v.float().round() as i32;
                    if c > 0 {
                        combo_points = c;
                    }
                }
                let dur = mind.vars.get(25).map_or(0, Value::int);
                let start = mind.vars.get(26).map_or(0, Value::int);
                let active_flag = mind.vars.get(29).is_some_and(Value::truthy);
                let elapsed = (self.clock.time_ms as i64) - (start as i64);
                if (active_flag || combo_points > 0) && dur > 0 && elapsed >= 0 && elapsed < dur as i64 {
                    combo_active = true;
                    combo_fill = (1.0 - (elapsed as f32 / dur as f32)).clamp(0.0, 1.0);
                }
            }
        }

        // Read active Laser-Washing Powder powerup timer from `"global"` (`GlobalActorModel`):
        //   vars[0] (Int_0): active powerup ID (0..=4; 5 = none)
        //   vars[1] (Int_1): start timestamp in ms (paused during cutscenes by GlobalActorModel)
        //   vars[2] (Int_2): max duration in ms (-1 when expired)
        let mut powerup_kind = None;
        let mut powerup_remaining_secs = 0.0f32;
        let mut powerup_fill = 0.0f32;
        if let Some(g) = self.actors.iter().find(|a| {
            a.name.eq_ignore_ascii_case("global") || a.model.as_deref() == Some("GlobalActorModel")
        }) {
            if let Some(mind) = &g.mind {
                let kind = mind.vars.get(0).map_or(5, Value::int);
                let start_ms = mind.vars.get(1).map_or(0, Value::int);
                let dur_ms = mind.vars.get(2).map_or(-1, Value::int);
                if (0..=4).contains(&kind) && dur_ms > 0 {
                    let elapsed_ms = (self.clock.time_ms as i64 - start_ms as i64).clamp(0, dur_ms as i64);
                    let rem_ms = (dur_ms as i64 - elapsed_ms).max(0);
                    if rem_ms > 0 {
                        powerup_kind = Some(kind as u8);
                        powerup_remaining_secs = rem_ms as f32 / 1000.0;
                        powerup_fill = (rem_ms as f32 / dur_ms as f32).clamp(0.0, 1.0);
                    }
                }
            }
        }

        // Find an active visible damaged enemy (or Rayman's strafe lock-on
        // target) for the target health bar.
        let mut target_name = None;
        let mut target_hp = 0;
        let mut target_hp_max = 0;
        if let Some(main) = self.main_actor {
            let main_pos = self.actors[main].position();
            // Rayman stores his current lock-on target perso in DSG var 152 (or 147).
            let locked_actor = self.actors[main]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(152).or_else(|| m.vars.get(147)))
                .and_then(|v| self.actor_of_value(v));
            let mut best: Option<(f32, &crate::Actor)> = None;
            for (idx, a) in self.actors.iter().enumerate() {
                if idx == main || !a.active || !a.visible() || a.hit_points_max <= 0 || a.hit_points <= 0 {
                    continue;
                }
                let is_locked = locked_actor == Some(idx);
                let damaged = a.hit_points < a.hit_points_max;
                if !is_locked && !damaged {
                    continue;
                }
                let dist = a.position().distance(main_pos);
                if dist > 30.0 {
                    continue;
                }
                let score = if is_locked { dist * 0.1 } else { dist };
                if best.is_none_or(|(bd, _)| score < bd) {
                    best = Some((score, a));
                }
            }
            if let Some((_, enemy)) = best {
                target_name = Some(enemy.family.clone().unwrap_or_else(|| enemy.name.clone()));
                target_hp = enemy.hit_points;
                target_hp_max = enemy.hit_points_max;
            }
        }

        let texts = self.game_flow.texts.values().filter(|t| t.alpha > 0.01 && !t.text.is_empty()).cloned().collect();

        HudSnapshot {
            hp,
            hp_max,
            hp_extending,
            score_total: self.game_flow.save.total_score().max(live_level_score),
            score_level: live_level_score,
            combo_points,
            combo_active,
            combo_fill,
            cages_total: live_cages_total,
            cages_level: live_cages_level,
            powerup_kind,
            powerup_remaining_secs,
            powerup_fill,
            target_name,
            target_hp,
            target_hp_max,
            texts,
            sprites: self.effects.hud_sprites.clone(),
            score_popups: self.effects.score_popups.clone(),
            cine_combo_hud: self.effects.cine_combo_hud,
            bonus_gauge: self.effects.bonus_gauge,
            turret_reticle: self.turret_reticle(),
            screen_fade: self.effects.screen_fade,
        }
    }

    fn assign_text_target(&mut self, ai: &Ai, target: &Tree, text: String, cx: Cx) {
        if target.node.kind == NodeKind::TextRef {
            let idx = target.node.param as usize;
            if idx >= self.texts.len() && idx < 65536 {
                self.texts.resize_with(idx + 1, || std::sync::Arc::from(""));
            }
            if let Some(slot) = self.texts.get_mut(idx) {
                *slot = std::sync::Arc::from(text);
            }
        } else {
            self.assign(ai, target, Value::text(&text), cx);
        }
    }

    /// Handle AST-writing game-flow / text / array procedures before generic
    /// argument evaluation. Returns `true` if handled.
    pub(crate) fn game_flow_ast_procedure(&mut self, name: &str, ai: &Ai, t: &Tree, cx: Cx) -> bool {
        let scope = Cx::of(cx.scope);
        match name {
            "IntToText" => {
                if let (Some(dst), Some(val_tree)) = (t.children.first(), t.children.get(1)) {
                    let n = self.eval(ai, val_tree, scope).int();
                    self.assign_text_target(ai, dst, n.to_string(), cx);
                }
                true
            }
            "FloatToText" => {
                if let (Some(dst), Some(val_tree)) = (t.children.first(), t.children.get(1)) {
                    let v = self.eval(ai, val_tree, scope).float();
                    let dec = t.children.get(2).map_or(2, |c| self.eval(ai, c, scope).int().clamp(0, 6)) as usize;
                    self.assign_text_target(ai, dst, format!("{v:.dec$}"), cx);
                }
                true
            }
            "FormateTexte" => {
                if let (Some(a_t), Some(b_t), Some(dst)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let a = text_of(&self.eval(ai, a_t, scope));
                    let b = text_of(&self.eval(ai, b_t, scope));
                    let combined = if a.contains("%s") { a.replacen("%s", &b, 1) } else { format!("{a}{b}") };
                    self.assign_text_target(ai, dst, combined, cx);
                }
                true
            }
            "FormateTexteTime" => {
                if let (Some(fmt_t), Some(val_t), Some(dst)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let fmt = text_of(&self.eval(ai, fmt_t, scope));
                    let val = self.eval(ai, val_t, scope).int();
                    self.assign_text_target(ai, dst, format_time_template(&fmt, val), cx);
                }
                true
            }
            "CreateTextWithParamFormat" => {
                if let (Some(dst), Some(fmt_t), Some(val_t)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let fmt = text_of(&self.eval(ai, fmt_t, scope));
                    let val = self.eval(ai, val_t, scope).int();
                    self.assign_text_target(ai, dst, format_int_template(&fmt, val), cx);
                }
                true
            }
            "SetBooleanInArray" => {
                // `SetBooleanInArray(array_target, index, bool_val)`
                if let (Some(arr_t), Some(idx_t), Some(val_t)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let idx = self.eval(ai, idx_t, scope).int();
                    let val = Value::Bool(self.eval(ai, val_t, scope).truthy());
                    self.assign_array_element(ai, arr_t, idx, val, cx);
                }
                true
            }
            "DeletePersoAtInList" => {
                if let (Some(list_t), Some(idx_t)) = (t.children.first(), t.children.get(1)) {
                    let idx = self.eval(ai, idx_t, scope).int();
                    if let (Some((owner, var_idx)), Ok(i)) = (self.resolve_var_target(ai, list_t, cx), usize::try_from(idx)) {
                        if let Some(Value::Array(items)) = self.actors[owner].mind.as_mut().and_then(|m| m.vars.get_mut(var_idx)) {
                            if i < items.len() {
                                items.remove(i);
                            }
                        }
                    }
                }
                true
            }
            "FindPersoAndDeleteInList" => {
                if let (Some(list_t), Some(perso_t)) = (t.children.first(), t.children.get(1)) {
                    let target_ptr = self.eval(ai, perso_t, scope).ptr();
                    if let (Some((owner, var_idx)), Some(p)) = (self.resolve_var_target(ai, list_t, cx), target_ptr) {
                        if let Some(Value::Array(items)) = self.actors[owner].mind.as_mut().and_then(|m| m.vars.get_mut(var_idx)) {
                            if let Some(pos) = items.iter().position(|v| v.ptr() == Some(p)) {
                                items.remove(pos);
                            }
                        }
                    }
                }
                true
            }
            "ListAffectPersoTypeZDE" => {
                if let (Some(list_t), Some(zone_t), Some(mask_t)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let zone_no = self.eval(ai, zone_t, scope).int();
                    let mask = self.eval(ai, mask_t, scope).int() as u16;
                    if let Some((owner, var_idx)) = self.resolve_var_target(ai, list_t, cx) {
                        let found: Vec<Value> = if zone_no >= 1 {
                            self.actors_touching_zde_type(cx.me, (zone_no - 1) as usize, mask)
                                .into_iter()
                                .map(|p| Value::Ptr(Some(p)))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        if let Some(slot) = self.actors[owner].mind.as_mut().and_then(|m| m.vars.get_mut(var_idx)) {
                            *slot = Value::Array(found);
                        }
                    }
                }
                true
            }
            "SortArray" => {
                if let (Some(arr_t), Some(cnt_t), Some(ord_t)) = (t.children.first(), t.children.get(1), t.children.get(2)) {
                    let count = self.eval(ai, cnt_t, scope).int().max(0) as usize;
                    let desc = self.eval(ai, ord_t, scope).int() != 0;
                    if let Some((owner, var_idx)) = self.resolve_var_target(ai, arr_t, cx) {
                        if let Some(Value::Array(items)) = self.actors[owner].mind.as_mut().and_then(|m| m.vars.get_mut(var_idx)) {
                            let n = count.min(items.len());
                            items[..n].sort_by(|a, b| {
                                let ord = a.float().total_cmp(&b.float());
                                if desc { ord.reverse() } else { ord }
                            });
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn resolve_var_target(&mut self, ai: &Ai, target: &Tree, cx: Cx) -> Option<(ActorId, usize)> {
        match target.node.kind {
            NodeKind::DsgVarRef | NodeKind::DsgVar => Some((cx.scope, target.node.param as usize)),
            NodeKind::Operator if target.node.name() == Some("Operator_Dot") => {
                let lhs = target.children.first()?;
                let rhs = target.children.get(1)?;
                let lhs_val = self.eval(ai, lhs, Cx::of(cx.scope));
                let owner = self.actor_of_value(&lhs_val)?;
                Some((owner, rhs.node.param as usize))
            }
            _ => None,
        }
    }

    fn assign_array_element(&mut self, ai: &Ai, arr_target: &Tree, idx: i32, val: Value, cx: Cx) {
        let Ok(i) = usize::try_from(idx) else { return };
        let Some((owner, var_idx)) = self.resolve_var_target(ai, arr_target, cx) else { return };
        if let Some(mind) = self.actors[owner].mind.as_mut() {
            if let Some(Value::Array(items)) = mind.vars.get_mut(var_idx) {
                if matches!(items.first(), Some(Value::Bool(_))) {
                    if i < items.len() {
                        items[i] = val;
                    }
                } else {
                    // `IntegerArray` bit-packed boolean array (32 bits per i32, e.g. `"global".IntegerArray_46`).
                    let (word, bit) = (i / 32, i % 32);
                    if let Some(slot) = items.get_mut(word) {
                        let mut bits = slot.int() as u32;
                        if val.truthy() {
                            bits |= 1u32 << bit;
                        } else {
                            bits &= !(1u32 << bit);
                        }
                        *slot = Value::Int(bits as i32);
                    }
                }
            }
        }
    }

    pub(crate) fn game_flow_condition(&self, name: &str) -> Option<bool> {
        match name {
            // Bink video cinematics are not played inline; report finished so
            // scripted cutscenes (e.g. intro_10 flight) advance cleanly.
            "IsCinePlaying" => Some(false),
            // Level streaming is synchronous once a transition fires, so no
            // background load is ever in progress during play.
            "LoadInProgress" => Some(false),
            _ => None,
        }
    }

    pub(crate) fn game_flow_function(&self, name: &str, args: &[Value]) -> Option<Value> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        Some(match name {
            "SAV2_GetValue" => {
                let key = text_of(&arg(0));
                Value::Int(self.game_flow.save.scalars.get(&key).copied().unwrap_or(0))
            }
            "SAV2_GetValueIndex" => {
                let key = text_of(&arg(0));
                let idx = usize::try_from(arg(1).int()).ok();
                let v = idx
                    .and_then(|i| self.game_flow.save.arrays.get(&key)?.get(i).copied())
                    .unwrap_or(0);
                Value::Int(v)
            }
            "SAV2_DoVarsNeedToBeSet" => {
                // True (1) when no saved state exists yet so init scripts populate defaults.
                let empty = self.game_flow.save.scalars.is_empty() && self.game_flow.save.arrays.is_empty();
                Value::Int(if empty { 1 } else { 0 })
            }
            "R3GetScore" => {
                let idx = usize::try_from(arg(0).int()).ok();
                Value::Int(idx.and_then(|i| self.game_flow.save.scores.get(i).copied()).unwrap_or(0))
            }
            "R3GetNbCage" => {
                let idx = usize::try_from(arg(0).int()).ok();
                Value::Int(idx.and_then(|i| self.game_flow.save.cages.get(i).copied()).unwrap_or(0))
            }
            _ => return None,
        })
    }

    pub(crate) fn game_flow_procedure(&mut self, name: &str, args: &[Value], _me: ActorId) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        match name {
            // --- Level & menu transitions ---
            "ChangeMap" | "ChangeMapWithTransition" | "ChangeMapNoAutosave" => {
                let target = text_of(&arg(0)).trim().to_string();
                if !target.is_empty() {
                    self.game_flow.pending_map = Some(target);
                }
            }
            "PlayerIsDead" | "PlayerIsDeadWithPlacement" => {
                self.game_flow.reload_requested = true;
            }
            "EnqueueVideo" => {
                let name = text_of(&arg(0)).trim().to_string();
                let skippable = arg(1).int() != 0;
                if !name.is_empty() {
                    let filename = self.resolve_video_filename(&name);
                    if let Some(existing) = self
                        .game_flow
                        .queued_videos
                        .iter_mut()
                        .find(|v| v.name.eq_ignore_ascii_case(&name))
                    {
                        existing.filename = filename;
                        existing.skippable = existing.skippable || skippable;
                    } else {
                        self.game_flow.queued_videos.push(VideoRequest { name, filename, skippable });
                    }
                }
            }
            "PlayVideo" => self.game_flow.play_video_now = true,
            "PlayVideoAfterLevel" => self.game_flow.play_video_after_level = true,
            "StartCine" => {
                let name = text_of(&arg(0));
                self.start_cine(&name);
            }
            "EndCine" => {
                let name = text_of(&arg(0));
                self.end_cine(&name);
            }
            "Begin2DMenu" => self.game_flow.menu_request = Some(MenuRequest::Main),
            "Begin2DMenuStart" => self.game_flow.menu_request = Some(MenuRequest::Start),
            "Begin2DMenuPhoto" => self.game_flow.menu_request = Some(MenuRequest::Photo),
            "Begin2DMenuBonus" => self.game_flow.menu_request = Some(MenuRequest::Bonus),
            "Begin2DMenuBonusExit" => self.game_flow.menu_request = Some(MenuRequest::BonusExit),

            // --- Save variables (`SAV2_*`) ---
            "SAV2_SetValue" | "SAV2_AddSingleValueForSave" => {
                let key = text_of(&arg(0));
                if !key.is_empty() {
                    self.game_flow.save.scalars.insert(key, arg(1).int());
                    self.game_flow.save.dirty = true;
                }
            }
            "SAV2_SetValueIndex" => {
                let key = text_of(&arg(0));
                if !key.is_empty() {
                    if let Ok(idx) = usize::try_from(arg(1).int()) {
                        if idx < 4096 {
                            let entry = self.game_flow.save.arrays.entry(key).or_default();
                            if entry.len() <= idx {
                                entry.resize(idx + 1, 0);
                            }
                            entry[idx] = arg(2).int();
                            self.game_flow.save.dirty = true;
                        }
                    }
                }
            }
            "SAV2_AddArrayForSave" => {
                let key = text_of(&arg(0));
                if !key.is_empty() {
                    if let Value::Array(items) = arg(1) {
                        let vals = items.into_iter().map(|v| v.int()).collect();
                        self.game_flow.save.arrays.insert(key, vals);
                        self.game_flow.save.dirty = true;
                    }
                }
            }
            "SAV2_AutoSaveOnDisk" => {
                self.game_flow.save.dirty = true;
            }

            // --- Rayman 3 campaign progression (`R3Set*`) ---
            "R3SetScore" => {
                if let Ok(idx) = usize::try_from(arg(0).int()) {
                    let val = arg(1).int();
                    if let Some(slot) = self.game_flow.save.scores.get_mut(idx) {
                        // Preserve high scores on chapter replays (`idx` 1..=9) while
                        // keeping total (`idx` 0) at least the sum of all world scores.
                        *slot = (*slot).max(val);
                        if (1..=9).contains(&idx) {
                            let sum: i32 = self.game_flow.save.scores[1..=9].iter().sum();
                            self.game_flow.save.scores[0] = self.game_flow.save.scores[0].max(sum);
                        }
                        self.game_flow.save.dirty = true;
                    }
                }
            }
            "R3SetNbCage" => {
                if let Ok(idx) = usize::try_from(arg(0).int()) {
                    let val = arg(1).int();
                    if let Some(slot) = self.game_flow.save.cages.get_mut(idx) {
                        *slot = (*slot).max(val);
                        if (1..=9).contains(&idx) {
                            let sum: i32 = self.game_flow.save.cages[1..=9].iter().sum();
                            self.game_flow.save.cages[0] = self.game_flow.save.cages[0].max(sum);
                        }
                        self.game_flow.save.dirty = true;
                    }
                }
            }
            "R3SetCurrentEnvNumber" => {
                let env = arg(0).int();
                if self.game_flow.revisit_env == 0 {
                    self.game_flow.save.current_env = self.game_flow.save.current_env.max(env);
                    self.game_flow.save.dirty = true;
                }
            }
            "R3SetNbCineOpen" => {
                self.game_flow.save.cine_open = self.game_flow.save.cine_open.max(arg(0).int());
                self.game_flow.save.dirty = true;
            }
            "R3SetNbBonusOpen" => {
                self.game_flow.save.bonus_open = self.game_flow.save.bonus_open.max(arg(0).int());
                self.game_flow.save.dirty = true;
            }
            "R3SetAutoSave" => {
                self.game_flow.save.auto_save_enabled = arg(0).truthy();
            }
            "R3SetEndOfGame" => {
                if arg(0).truthy() {
                    self.game_flow.save.end_of_game = true;
                    self.game_flow.save.dirty = true;
                }
            }

            // --- On-screen HUD text (`JffTxt_*`) ---
            // `JffTxt_Affiche*InitPause` only registers console disconnect/VMS
            // pause message templates at level startup; it does not display text.
            "JffTxt_AffichePadInitPause" | "JffTxt_AfficheVmsInitPause" | "JffTxt_AfficheMultitapInitPause" => {}
            "JffTxt_Affiche" => {
                let slot = arg(0).int();
                let pos = arg(1).vector();
                let raw = text_of(&arg(2));
                let raw_alpha = arg(3).float();
                let (text, align) = clean_game_text(&raw);
                if text.is_empty() || raw_alpha <= 0.5 {
                    self.game_flow.texts.remove(&slot);
                    self.game_flow.fade_targets.remove(&slot);
                } else {
                    let alpha = (raw_alpha / 255.0).clamp(0.0, 1.0);
                    let color = self
                        .game_flow
                        .text_colors
                        .get(&slot)
                        .copied()
                        .unwrap_or(self.game_flow.default_text_color);
                    self.game_flow.fade_targets.remove(&slot);
                    self.game_flow.texts.insert(
                        slot,
                        HudText {
                            slot,
                            pos: [pos.x, pos.y],
                            size: if pos.z > 0.5 { pos.z } else { 10.0 },
                            text,
                            align,
                            alpha,
                            color,
                            ttl: f32::INFINITY,
                        },
                    );
                }
            }
            "JffTxt_Extend" => {
                // `JffTxt_Extend(slot, mode, val)`: mode 0 clears the slot.
                let slot = arg(0).int();
                if arg(1).int() == 0 {
                    self.game_flow.texts.remove(&slot);
                    self.game_flow.fade_targets.remove(&slot);
                }
            }
            "JffTxt_SetColor" => {
                let slot = arg(0).int();
                let rgb = [
                    arg(1).int().clamp(0, 255) as u8,
                    arg(2).int().clamp(0, 255) as u8,
                    arg(3).int().clamp(0, 255) as u8,
                ];
                self.game_flow.text_colors.insert(slot, rgb);
                if let Some(t) = self.game_flow.texts.get_mut(&slot) {
                    t.color = rgb;
                }
            }
            "ChangeTextDefaultColor" => {
                self.game_flow.default_text_color = [
                    arg(0).int().clamp(0, 255) as u8,
                    arg(1).int().clamp(0, 255) as u8,
                    arg(2).int().clamp(0, 255) as u8,
                ];
            }
            "JffTxt_DoFadeIn" => {
                self.game_flow.fade_targets.insert(arg(0).int(), 1.0);
            }
            "JffTxt_DoFadeOut" => {
                self.game_flow.fade_targets.insert(arg(0).int(), 0.0);
            }
            _ => return false,
        }
        true
    }
}

fn text_of(v: &Value) -> String {
    match v {
        Value::Text(s) => s.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format!("{f}"),
        _ => String::new(),
    }
}
