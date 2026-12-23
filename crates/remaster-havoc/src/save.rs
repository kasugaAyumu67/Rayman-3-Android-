//! Multi-slot persistent campaign save manager
//! (`~/.local/share/remaster-havoc/saves/slot_{1..3}.toml`, overridable via
//! `RH_SAVE_FILE`).
//!
//! Bridges `r3_sim::SaveState` (`SAV2_*` variables, `R3SetScore`, `R3SetNbCage`,
//! and canonical 9-world campaign progression) to TOML on disk with atomic
//! writes and seamless migration from legacy single-file `save.toml`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use r3_sim::SaveState;
use serde::{Deserialize, Serialize};

/// Number of campaign save slots available to the player.
pub const SLOT_COUNT: usize = 3;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct SaveFile {
    last_level: Option<String>,
    furthest_level: Option<String>,
    completed_levels: BTreeSet<String>,
    unlocked_levels: BTreeSet<String>,
    play_time_secs: f64,
    updated_epoch_secs: u64,
    current_env: i32,
    cine_open: i32,
    bonus_open: i32,
    end_of_game: bool,
    auto_save_enabled: bool,
    scores: Vec<i32>,
    cages: Vec<i32>,
    scalars: BTreeMap<String, i32>,
    arrays: BTreeMap<String, Vec<i32>>,
}

impl From<&SaveState> for SaveFile {
    fn from(s: &SaveState) -> Self {
        Self {
            last_level: s.last_level.clone(),
            furthest_level: s.furthest_level.clone(),
            completed_levels: s.completed_levels.clone(),
            unlocked_levels: s.unlocked_levels.clone(),
            play_time_secs: s.play_time_secs,
            updated_epoch_secs: s.updated_epoch_secs,
            current_env: s.current_env,
            cine_open: s.cine_open,
            bonus_open: s.bonus_open,
            end_of_game: s.end_of_game,
            auto_save_enabled: s.auto_save_enabled,
            scores: s.scores.to_vec(),
            cages: s.cages.to_vec(),
            scalars: s.scalars.clone(),
            arrays: s.arrays.clone(),
        }
    }
}

impl From<SaveFile> for SaveState {
    fn from(f: SaveFile) -> Self {
        let mut s = SaveState {
            scalars: f.scalars,
            arrays: f.arrays,
            scores: [0; 16],
            cages: [0; 16],
            current_env: if f.current_env > 0 { f.current_env } else { 1 },
            cine_open: f.cine_open,
            bonus_open: f.bonus_open,
            end_of_game: f.end_of_game,
            auto_save_enabled: f.auto_save_enabled,
            last_level: f.last_level,
            furthest_level: f.furthest_level,
            completed_levels: f.completed_levels,
            unlocked_levels: f.unlocked_levels,
            play_time_secs: f.play_time_secs.max(0.0),
            updated_epoch_secs: f.updated_epoch_secs,
            dirty: false,
        };
        for (dst, src) in s.scores.iter_mut().zip(f.scores.into_iter()) {
            *dst = src;
        }
        for (dst, src) in s.cages.iter_mut().zip(f.cages.into_iter()) {
            *dst = src;
        }
        s.normalize_progression();
        s
    }
}

/// All 3 campaign save slots plus the currently selected slot index and latest quicksave metadata.
#[derive(Debug, Clone)]
pub struct SaveBank {
    pub slots: [Option<SaveState>; SLOT_COUNT],
    pub active_slot: usize,
    /// Metadata for the most recent full-state quicksave (`F5`), if present on disk.
    pub quicksave: Option<QuicksaveMeta>,
}

impl Default for SaveBank {
    fn default() -> Self {
        Self { slots: [None, None, None], active_slot: 0, quicksave: None }
    }
}

impl SaveBank {
    /// Loads all 3 save slots from disk, automatically migrating any legacy
    /// `save.toml` into Slot 1 if `slot_1.toml` does not exist yet.
    pub fn load() -> Self {
        let mut bank = Self::load_from_paths(slot_paths(), active_slot_path(), legacy_save_path());
        bank.quicksave = load_quicksave_meta();
        bank
    }

    pub fn refresh_quicksave(&mut self) {
        self.quicksave = load_quicksave_meta();
    }

    fn load_from_paths(
        paths: [Option<PathBuf>; SLOT_COUNT],
        active_path: Option<PathBuf>,
        legacy_path: Option<PathBuf>,
    ) -> Self {
        // Migrate legacy single-file `save.toml` into Slot 1 once if Slot 1 is empty.
        if let (Some(slot1), Some(legacy)) = (&paths[0], &legacy_path) {
            if !slot1.exists() && legacy.exists() {
                if let Some(migrated) = read_save_file(legacy) {
                    if has_progress(&migrated) && write_save_file(slot1, &migrated) {
                        log::info!(
                            "save: migrated legacy {} into Slot 1 ({})",
                            legacy.display(),
                            slot1.display()
                        );
                    }
                }
            }
        }

        let mut slots: [Option<SaveState>; SLOT_COUNT] = [None, None, None];
        for (i, path) in paths.iter().enumerate() {
            if let Some(p) = path {
                if let Some(state) = read_save_file(p) {
                    if has_progress(&state) {
                        slots[i] = Some(state);
                    }
                }
            }
        }

        let mut active_slot = active_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&i| i < SLOT_COUNT)
            .unwrap_or(0);

        // If the persisted active slot is empty but another slot has progress,
        // keep the user's explicit selection if active_path existed; otherwise pick the first occupied slot.
        if active_path.as_deref().is_none_or(|p| !p.exists()) && slots[active_slot].is_none() {
            if let Some(first_used) = slots.iter().position(Option::is_some) {
                active_slot = first_used;
            }
        }

        Self { slots, active_slot, quicksave: None }
    }

    pub fn active(&self) -> Option<&SaveState> {
        self.slots.get(self.active_slot)?.as_ref()
    }

    pub fn slot(&self, idx: usize) -> Option<&SaveState> {
        self.slots.get(idx)?.as_ref()
    }

    pub fn select_slot(&mut self, slot: usize) {
        if slot >= SLOT_COUNT {
            return;
        }
        self.active_slot = slot;
        if let Some(path) = active_slot_path() {
            let _ = write_atomic(&path, &slot.to_string());
        }
    }

    /// Saves `state` into `slot` (updating timestamp and writing atomically to disk).
    pub fn save_slot(&mut self, slot: usize, mut state: SaveState) -> bool {
        if slot >= SLOT_COUNT {
            return false;
        }
        state.normalize_progression();
        state.touch_timestamp();
        state.dirty = false;
        let ok = write_slot_state(slot, &state);
        self.slots[slot] = Some(state);
        self.select_slot(slot);
        ok
    }

    /// Starts a brand-new campaign in `slot` at `intro_10` and saves immediately.
    pub fn start_new_campaign(&mut self, slot: usize) -> SaveState {
        let fresh = SaveState::new_campaign();
        self.save_slot(slot, fresh.clone());
        fresh
    }

    /// Deletes a save slot both in memory and on disk.
    pub fn delete_slot(&mut self, slot: usize) -> bool {
        if slot >= SLOT_COUNT {
            return false;
        }
        self.slots[slot] = None;
        if let Some(path) = slot_path(slot) {
            if path.exists() {
                if let Err(e) = std::fs::remove_file(&path) {
                    log::warn!("save: could not delete {}: {e}", path.display());
                    return false;
                }
                log::info!("save: deleted slot {} ({})", slot + 1, path.display());
            }
        }
        true
    }
}

/// Legacy single-file path (`~/.local/share/remaster-havoc/save.toml`), used
/// only for automatic one-time migration into Slot 1 when `RH_SAVE_FILE` is unset.
fn legacy_save_path() -> Option<PathBuf> {
    if std::env::var_os("RH_SAVE_FILE").is_some_and(|p| !p.is_empty()) {
        return None;
    }
    dirs::data_local_dir().map(|d| d.join("remaster-havoc").join("save.toml"))
}

/// Disk path for save slot `0..SLOT_COUNT`.
pub fn slot_path(slot: usize) -> Option<PathBuf> {
    if slot >= SLOT_COUNT {
        return None;
    }
    if let Some(p) = std::env::var_os("RH_SAVE_FILE") {
        if !p.is_empty() {
            let base = PathBuf::from(p);
            if slot == 0 {
                return Some(base);
            }
            let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("save");
            let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("toml");
            return Some(base.with_file_name(format!("{stem}_{}.{ext}", slot + 1)));
        }
    }
    dirs::data_local_dir().map(|d| {
        d.join("remaster-havoc")
            .join("saves")
            .join(format!("slot_{}.toml", slot + 1))
    })
}

fn slot_paths() -> [Option<PathBuf>; SLOT_COUNT] {
    [slot_path(0), slot_path(1), slot_path(2)]
}

fn active_slot_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RH_SAVE_FILE") {
        if !p.is_empty() {
            let base = PathBuf::from(p);
            let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("save");
            return Some(base.with_file_name(format!("{stem}_active.txt")));
        }
    }
    dirs::data_local_dir().map(|d| d.join("remaster-havoc").join("saves").join("active.txt"))
}

pub fn has_progress(s: &SaveState) -> bool {
    s.last_level.is_some()
        || s.furthest_level.is_some()
        || !s.unlocked_levels.is_empty()
        || !s.completed_levels.is_empty()
        || s.total_score() > 0
        || s.total_cages() > 0
        || s.end_of_game
        || !s.scalars.is_empty()
        || !s.arrays.is_empty()
}

fn read_save_file(path: &Path) -> Option<SaveState> {
    let text = std::fs::read_to_string(path).ok()?;
    match toml::from_str::<SaveFile>(&text) {
        Ok(file) => Some(SaveState::from(file)),
        Err(e) => {
            log::warn!("save: failed to parse {}: {e}", path.display());
            None
        }
    }
}

fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path)
}

fn write_save_file(path: &Path, state: &SaveState) -> bool {
    let file = SaveFile::from(state);
    let Ok(toml_str) = toml::to_string_pretty(&file) else { return false };
    match write_atomic(path, &toml_str) {
        Ok(()) => {
            log::info!(
                "save: wrote {} (level={:?}, furthest={:?}, score={}, cages={}, done={})",
                path.display(),
                state.last_level,
                state.furthest_level,
                state.total_score(),
                state.total_cages(),
                state.completed_levels.len()
            );
            true
        }
        Err(e) => {
            log::warn!("save: could not write {}: {e}", path.display());
            false
        }
    }
}

/// Writes `state` directly to `slot` (`0..SLOT_COUNT`) on disk atomically.
pub fn write_slot_state(slot: usize, state: &SaveState) -> bool {
    let Some(path) = slot_path(slot) else { return false };
    let mut stamped = state.clone();
    stamped.normalize_progression();
    stamped.touch_timestamp();
    write_save_file(&path, &stamped)
}

/// Formats accumulated campaign playtime concisely (e.g. `"1h 24m"`, `"12m"`, `"45s"`).
pub fn format_play_time(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    let hours = total / 3600;
    let mins = (total % 3600) / 60;
    let rem = total % 60;
    if hours > 0 {
        format!("{hours}h {mins:02}m")
    } else if mins > 0 {
        format!("{mins}m {rem:02}s")
    } else {
        format!("{rem}s")
    }
}

/// Formats a Unix epoch timestamp into a concise relative string (`"Just now"`, `"5m ago"`, etc.).
pub fn format_saved_age(epoch_secs: u64) -> String {
    if epoch_secs == 0 {
        return String::new();
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let delta = now.saturating_sub(epoch_secs);
    if delta < 60 {
        "Just now".to_owned()
    } else if delta < 3600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86400 {
        format!("{}h ago", delta / 3600)
    } else {
        format!("{}d ago", delta / 86400)
    }
}

/// Formats a Unix epoch timestamp into concise local date & time (`"Dec 22, 16:45"`).
pub fn format_local_datetime(epoch_secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            _pad: [usize; 8],
        }
        extern "C" {
            fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
        }
        let t = epoch_secs as i64;
        let mut tm = Tm {
            tm_sec: 0,
            tm_min: 0,
            tm_hour: 0,
            tm_mday: 1,
            tm_mon: 0,
            tm_year: 0,
            tm_wday: 0,
            tm_yday: 0,
            tm_isdst: 0,
            _pad: [0; 8],
        };
        let ptr = unsafe { localtime_r(&t, &mut tm) };
        if !ptr.is_null() {
            let mon = MONTHS.get(tm.tm_mon as usize).copied().unwrap_or("???");
            return format!("{mon} {}, {:02}:{:02}", tm.tm_mday, tm.tm_hour, tm.tm_min);
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct FileTimeWin {
            low_date_time: u32,
            high_date_time: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SystemTimeWin {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            millis: u16,
        }
        extern "system" {
            fn FileTimeToSystemTime(ft: *const FileTimeWin, st: *mut SystemTimeWin) -> i32;
            fn SystemTimeToTzSpecificLocalTime(
                tz: *const std::ffi::c_void,
                utc: *const SystemTimeWin,
                local: *mut SystemTimeWin,
            ) -> i32;
        }
        // Windows FILETIME counts 100-ns intervals since 1601-01-01 UTC
        // (11_644_473_600 seconds before Unix epoch 1970-01-01 UTC).
        let ticks = epoch_secs.saturating_add(11_644_473_600).saturating_mul(10_000_000);
        let ft = FileTimeWin {
            low_date_time: ticks as u32,
            high_date_time: (ticks >> 32) as u32,
        };
        let mut utc_st = SystemTimeWin {
            year: 0,
            month: 1,
            day_of_week: 0,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            millis: 0,
        };
        let mut local_st = utc_st;
        let ok = unsafe {
            FileTimeToSystemTime(&ft, &mut utc_st) != 0
                && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc_st, &mut local_st) != 0
        };
        if ok {
            let mon = MONTHS.get(local_st.month.saturating_sub(1) as usize).copied().unwrap_or("???");
            return format!("{mon} {}, {:02}:{:02}", local_st.day, local_st.hour, local_st.minute);
        }
    }
    #[allow(unreachable_code)]
    {
        // Pure-Rust UTC fallback (Howard Hinnant's civil-from-days algorithm).
        let days = (epoch_secs / 86_400) as i64;
        let rem = epoch_secs % 86_400;
        let hour = rem / 3600;
        let min = (rem % 3600) / 60;
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let mon = MONTHS.get((m - 1) as usize).copied().unwrap_or("???");
        format!("{mon} {d}, {hour:02}:{min:02} UTC")
    }
}

// ---------------------------------------------------------------------------
// Full-state quicksave (`quicksave.r3qs`)
// ---------------------------------------------------------------------------

const QS_MAGIC: &[u8; 4] = b"R3QS";
const QS_VERSION: u32 = 1;

/// Lightweight metadata stored in the header of `quicksave.r3qs` so the Main
/// Menu and Play screen can display the quicksave's exact level and save time
/// without reading the full world payload.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QuicksaveMeta {
    pub level: String,
    pub slot: Option<usize>,
    pub revisit_env: i32,
    pub saved_epoch_secs: u64,
    pub saved_time_display: String,
    pub score: i32,
    pub cages: i32,
    pub play_time_secs: f64,
    pub cam_yaw: f32,
    pub cam_pitch: f32,
    pub cam_distance: f32,
}

impl QuicksaveMeta {
    /// Display-friendly stage label (e.g. `"Clearleaf Forest · The Fairy Glade"` or `"Clearleaf Forest"`).
    pub fn stage_title(&self) -> String {
        r3_sim::campaign::find_stage(&self.level)
            .map(|(_, _, st)| st.title.to_owned())
            .unwrap_or_else(|| self.level.clone())
    }

    pub fn world_and_stage(&self) -> String {
        r3_sim::campaign::display_stage_label(&self.level)
    }

    /// Concise timestamp string combining saved clock time and relative age (e.g. `"Dec 22, 16:45 · 3m ago"`).
    pub fn time_label(&self) -> String {
        let base = if !self.saved_time_display.is_empty() {
            self.saved_time_display.clone()
        } else if self.saved_epoch_secs > 0 {
            format_local_datetime(self.saved_epoch_secs)
        } else {
            String::new()
        };
        let age = format_saved_age(self.saved_epoch_secs);
        match (base.is_empty(), age.is_empty()) {
            (false, false) => format!("{base} ({age})"),
            (false, true) => base,
            (true, false) => age,
            (true, true) => "Saved".to_owned(),
        }
    }
}

/// Complete quicksave loaded from disk: metadata header + binary `World` snapshot.
#[derive(Debug, Clone)]
pub struct QuicksaveFile {
    pub meta: QuicksaveMeta,
    pub world_bytes: Vec<u8>,
}

/// Disk path for the single-file full-state quicksave (`quicksave.r3qs`).
pub fn quicksave_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RH_SAVE_FILE") {
        if !p.is_empty() {
            let base = PathBuf::from(p);
            let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("save");
            return Some(base.with_file_name(format!("{stem}_quicksave.r3qs")));
        }
    }
    dirs::data_local_dir().map(|d| d.join("remaster-havoc").join("saves").join("quicksave.r3qs"))
}

fn write_atomic_bytes(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("r3qs.tmp");
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path)
}

/// Encodes `meta` and `world_bytes` into the `R3QS` container format.
pub fn encode_quicksave(meta: &QuicksaveMeta, world_bytes: &[u8]) -> Option<Vec<u8>> {
    let meta_toml = toml::to_string(meta).ok()?;
    let meta_bytes = meta_toml.as_bytes();
    let mut out = Vec::with_capacity(12 + meta_bytes.len() + world_bytes.len());
    out.extend_from_slice(QS_MAGIC);
    out.extend_from_slice(&QS_VERSION.to_le_bytes());
    out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(meta_bytes);
    out.extend_from_slice(world_bytes);
    Some(out)
}

fn parse_quicksave_header(bytes: &[u8]) -> Option<(QuicksaveMeta, usize)> {
    if bytes.len() < 12 || &bytes[0..4] != QS_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != QS_VERSION {
        return None;
    }
    let meta_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let payload_off = 12usize.checked_add(meta_len)?;
    if payload_off > bytes.len() {
        return None;
    }
    let meta_str = std::str::from_utf8(&bytes[12..payload_off]).ok()?;
    let meta: QuicksaveMeta = toml::from_str(meta_str).ok()?;
    if meta.level.is_empty() {
        return None;
    }
    Some((meta, payload_off))
}

/// Writes the full-state quicksave atomically to disk.
pub fn write_quicksave(meta: &QuicksaveMeta, world_bytes: &[u8]) -> bool {
    let Some(path) = quicksave_path() else { return false };
    write_quicksave_to_path(&path, meta, world_bytes)
}

pub fn write_quicksave_to_path(path: &Path, meta: &QuicksaveMeta, world_bytes: &[u8]) -> bool {
    let Some(encoded) = encode_quicksave(meta, world_bytes) else { return false };
    match write_atomic_bytes(path, &encoded) {
        Ok(()) => {
            log::info!(
                "quicksave: wrote {} (level={}, slot={:?}, {} KB)",
                path.display(),
                meta.level,
                meta.slot,
                encoded.len() / 1024
            );
            true
        }
        Err(e) => {
            log::warn!("quicksave: failed to write {}: {e}", path.display());
            false
        }
    }
}

/// Reads only the quicksave's metadata header from disk (fast path for menus).
pub fn load_quicksave_meta() -> Option<QuicksaveMeta> {
    let path = quicksave_path()?;
    load_quicksave_meta_from_path(&path)
}

pub fn load_quicksave_meta_from_path(path: &Path) -> Option<QuicksaveMeta> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).ok()?;
    if &head[0..4] != QS_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(head[4..8].try_into().ok()?);
    if version != QS_VERSION {
        return None;
    }
    let meta_len = u32::from_le_bytes(head[8..12].try_into().ok()?) as usize;
    if meta_len > 64 * 1024 {
        return None;
    }
    let mut meta_buf = vec![0u8; meta_len];
    f.read_exact(&mut meta_buf).ok()?;
    let meta_str = std::str::from_utf8(&meta_buf).ok()?;
    let meta: QuicksaveMeta = toml::from_str(meta_str).ok()?;
    (!meta.level.is_empty()).then_some(meta)
}

/// Loads the complete quicksave (metadata + world snapshot bytes) from disk.
pub fn load_quicksave() -> Option<QuicksaveFile> {
    let path = quicksave_path()?;
    load_quicksave_from_path(&path)
}

pub fn load_quicksave_from_path(path: &Path) -> Option<QuicksaveFile> {
    let bytes = std::fs::read(path).ok()?;
    let (meta, off) = parse_quicksave_header(&bytes)?;
    Some(QuicksaveFile { meta, world_bytes: bytes[off..].to_vec() })
}

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_state_round_trips_through_toml() {
        let mut s = SaveState::new_campaign();
        s.record_stage_completed("intro_10", Some("intro_15"), false);
        s.record_stage_completed("intro_15", Some("wood_11"), false);
        s.scores[2] = 4250;
        s.cages[2] = 3;
        s.play_time_secs = 742.5;
        s.scalars.insert("save current life".into(), 32);
        s.arrays.insert("global save".into(), vec![1, 0, 1, 1]);

        let text = toml::to_string_pretty(&SaveFile::from(&s)).unwrap();
        let back: SaveState = toml::from_str::<SaveFile>(&text).unwrap().into();
        assert_eq!(back.last_level.as_deref(), Some("wood_11"));
        assert_eq!(back.furthest_level.as_deref(), Some("wood_11"));
        assert_eq!(back.current_env, 2);
        assert_eq!(back.scores[2], 4250);
        assert_eq!(back.cages[2], 3);
        assert!(back.is_stage_unlocked("intro_10"));
        assert!(back.is_stage_unlocked("menu_00"));
        assert!(back.is_stage_unlocked("wood_11"));
        assert!(!back.is_stage_unlocked("wood_50"));
        assert!((back.play_time_secs - 742.5).abs() < 0.01);
        assert_eq!(back.scalars.get("save current life"), Some(&32));
        assert_eq!(back.arrays.get("global save").map(Vec::as_slice), Some(&[1, 0, 1, 1][..]));
    }

    #[test]
    fn legacy_save_migrates_to_slot_1_and_unlocks_campaign_prefix() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("rh_save_test_{unique}"));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let legacy = tmp_dir.join("save.toml");
        let s1 = tmp_dir.join("slot_1.toml");
        let s2 = tmp_dir.join("slot_2.toml");
        let s3 = tmp_dir.join("slot_3.toml");
        let active = tmp_dir.join("active.txt");

        // Write an old-format save.toml without furthest_level / unlocked_levels / completed_levels.
        std::fs::write(
            &legacy,
            r#"
last_level = "wood_50"
current_env = 2
scores = [9000, 5000, 4000]
cages = [5, 3, 2]
"#,
        )
        .unwrap();

        let bank = SaveBank::load_from_paths(
            [Some(s1.clone()), Some(s2.clone()), Some(s3.clone())],
            Some(active.clone()),
            Some(legacy.clone()),
        );
        assert!(s1.exists(), "legacy save.toml should migrate to slot_1.toml");
        let migrated = bank.slot(0).expect("slot 1 should be populated");
        assert_eq!(migrated.last_level.as_deref(), Some("wood_50"));
        assert_eq!(migrated.furthest_level.as_deref(), Some("wood_50"));
        assert!(migrated.is_world_unlocked(1));
        assert!(migrated.is_world_unlocked(2));
        assert!(!migrated.is_world_unlocked(3));
        assert!(migrated.completed_levels.contains("intro_10"));
        assert!(migrated.completed_levels.contains("menu_00"));
        assert!(migrated.completed_levels.contains("wood_19"));

        // Replaying an earlier stage must NOT regress furthest_level or last_level!
        let mut replaying = migrated.clone();
        replaying.record_stage_entered("intro_15", true);
        replaying.record_stage_completed("intro_15", Some("intro_17"), true);
        assert_eq!(replaying.last_level.as_deref(), Some("wood_50"));
        assert_eq!(replaying.furthest_level.as_deref(), Some("wood_50"));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn menu_intermissions_are_not_treated_as_menu_exits() {
        assert!(!r3_sim::campaign::is_return_to_menu_map("menu_00"));
        assert!(!r3_sim::campaign::is_return_to_menu_map("Menu_10"));
        assert!(!r3_sim::campaign::is_return_to_menu_map("menu_20"));
        assert!(!r3_sim::campaign::is_return_to_menu_map("menu_30"));
        assert!(r3_sim::campaign::is_return_to_menu_map("menumap"));
        assert!(r3_sim::campaign::is_return_to_menu_map("MenuMap"));
        assert!(r3_sim::campaign::is_return_to_menu_map("menu_40"));
    }

    #[test]
    fn quicksave_container_round_trips_meta_and_payload() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rh_qs_test_{unique}.r3qs"));
        let now = now_epoch_secs();
        let meta = QuicksaveMeta {
            level: "wood_11".to_owned(),
            slot: Some(0),
            revisit_env: 0,
            saved_epoch_secs: now,
            saved_time_display: format_local_datetime(now),
            score: 12340,
            cages: 7,
            play_time_secs: 615.0,
            cam_yaw: 1.25,
            cam_pitch: -0.22,
            cam_distance: 5.8,
        };
        let payload = vec![0x52, 0x33, 0x57, 0x31, 1, 2, 3, 4, 5];
        assert!(write_quicksave_to_path(&path, &meta, &payload));
        let meta_only = load_quicksave_meta_from_path(&path).expect("meta header loads");
        assert_eq!(meta_only, meta);
        assert!(!meta_only.saved_time_display.is_empty());
        assert!(meta_only.time_label().contains(&meta_only.saved_time_display));
        let full = load_quicksave_from_path(&path).expect("full quicksave loads");
        assert_eq!(full.meta, meta);
        assert_eq!(full.world_bytes, payload);
        let _ = std::fs::remove_file(&path);
    }
}
