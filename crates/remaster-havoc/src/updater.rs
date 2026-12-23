//! Background GitHub release version checker and automatic self-updater.
//!
//! Queries `JaChriCaeTob/remaster-havoc` published GitHub Releases, compares
//! SemVer versions, and downloads, verifies, extracts, atomically swaps the
//! running executable, and relaunches the new version on Linux, macOS, and
//! Windows without touching original Rayman 3 game files.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

use flate2::read::{DeflateDecoder, GzDecoder};
use serde::Deserialize;

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const REPO_SLUG: &str = "JaChriCaeTob/remaster-havoc";
pub const RELEASES_PAGE_URL: &str = "https://github.com/JaChriCaeTob/remaster-havoc/releases";

const API_LATEST_RELEASE: &str = "https://api.github.com/repos/JaChriCaeTob/remaster-havoc/releases/latest";
const API_RELEASES_LIST: &str = "https://api.github.com/repos/JaChriCaeTob/remaster-havoc/releases?per_page=10";

const MIN_BINARY_BYTES: u64 = 16 * 1024;
const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;

/// Parsed Semantic Version (`major.minor.patch[-pre]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().trim_start_matches(['v', 'V']);
        if trimmed.is_empty() {
            return None;
        }
        let no_build = trimmed.split('+').next().unwrap_or(trimmed);
        let (core, pre) = match no_build.split_once('-') {
            Some((c, p)) if !p.is_empty() => (c, Some(p.to_owned())),
            Some((c, _)) => (c, None),
            None => (no_build, None),
        };
        let mut parts = core.split('.');
        let major = parts.next()?.parse::<u64>().ok()?;
        let minor = parts.next()?.parse::<u64>().ok()?;
        let patch = match parts.next() {
            Some(p) => p.parse::<u64>().ok()?,
            None => 0,
        };
        if parts.next().is_some() {
            return None;
        }
        Some(Self { major, minor, patch, pre })
    }

    pub fn display_clean(&self) -> String {
        match &self.pre {
            Some(pre) => format!("{}.{}.{}-{pre}", self.major, self.minor, self.patch),
            None => format!("{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some(_), None) => std::cmp::Ordering::Less,
                (Some(a), Some(b)) => compare_prerelease(a, b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_prerelease(a: &str, b: &str) -> std::cmp::Ordering {
    for (pa, pb) in a.split('.').zip(b.split('.')) {
        let ord = match (pa.parse::<u64>(), pb.parse::<u64>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => pa.cmp(pb),
        };
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.split('.').count().cmp(&b.split('.').count())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    TarGz,
    Zip,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size: u64,
    pub kind: ArchiveKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub version: SemVer,
    pub tag_name: String,
    pub html_url: String,
    pub summary: String,
    pub asset: Option<ReleaseAsset>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateState {
    Idle,
    Checking { manual: bool },
    UpToDate { latest: Option<String>, manual: bool },
    Available(UpdateInfo),
    Downloading {
        info: UpdateInfo,
        downloaded: u64,
        total: u64,
    },
    Installing {
        info: UpdateInfo,
    },
    ReadyToRestart {
        version: String,
        exe_path: PathBuf,
    },
    Failed {
        message: String,
        manual: bool,
        retry_info: Option<UpdateInfo>,
    },
}

enum WorkerEvent {
    CheckFinished(Result<CheckOutcome, String>),
    DownloadProgress { downloaded: u64, total: u64 },
    Installing,
    InstallFinished(Result<(String, PathBuf), String>),
}

enum CheckOutcome {
    UpToDate(Option<String>),
    Available(UpdateInfo),
}

pub struct Updater {
    pub state: UpdateState,
    pub banner_dismissed: bool,
    auto_started_for_tag: Option<String>,
    auto_relaunch_pending: Option<PathBuf>,
    rx: Option<Receiver<WorkerEvent>>,
    cancel: Arc<AtomicBool>,
    pending_install: Option<UpdateInfo>,
    manual_request: bool,
}

impl Updater {
    pub fn new() -> Self {
        Self {
            state: UpdateState::Idle,
            banner_dismissed: false,
            auto_started_for_tag: None,
            auto_relaunch_pending: None,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            pending_install: None,
            manual_request: false,
        }
    }

    /// Returns the freshly installed executable path once an in-game update
    /// finishes installing so the UI can immediately restart into the new version.
    pub fn take_auto_relaunch(&mut self) -> Option<PathBuf> {
        self.auto_relaunch_pending.take()
    }

    /// Injects a simulated available update for UI testing (`--dev-update-banner <version>`).
    pub fn simulate_available(&mut self, version_str: &str) {
        let ver = SemVer::parse(version_str).unwrap_or(SemVer {
            major: 9,
            minor: 9,
            patch: 9,
            pre: None,
        });
        let tag = format!("v{}", ver.display_clean());
        let platform_suffix = current_platform_archive_hint();
        self.banner_dismissed = false;
        self.state = UpdateState::Available(UpdateInfo {
            version: ver.clone(),
            tag_name: tag.clone(),
            html_url: format!("{RELEASES_PAGE_URL}/tag/{tag}"),
            summary: "Performance improvements, bug fixes, and visual polish.".to_owned(),
            asset: Some(ReleaseAsset {
                name: format!("remaster-havoc-{}-{platform_suffix}", ver.display_clean()),
                download_url: format!(
                    "https://github.com/{REPO_SLUG}/releases/download/{tag}/remaster-havoc-{}-{platform_suffix}",
                    ver.display_clean()
                ),
                size: 9_800_000,
                kind: if cfg!(target_os = "windows") { ArchiveKind::Zip } else { ArchiveKind::TarGz },
            }),
        });
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self.state,
            UpdateState::Checking { .. } | UpdateState::Downloading { .. } | UpdateState::Installing { .. }
        )
    }

    /// Starts a non-blocking background version check against GitHub.
    pub fn start_check(&mut self, manual: bool) {
        // Android se actualiza desde el APK de GitHub Actions, no desde el propio juego.
        if cfg!(target_os = "android") || self.is_busy() {
            return;
        }
        self.manual_request = manual;
        if manual {
            self.banner_dismissed = false;
        }
        self.state = UpdateState::Checking { manual };
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let spawn = std::thread::Builder::new().name("update-check".into()).spawn(move || {
            let outcome = check_github_for_update();
            let _ = tx.send(WorkerEvent::CheckFinished(outcome));
        });
        if let Err(e) = spawn {
            self.rx = None;
            self.state = UpdateState::Failed {
                message: format!("Could not start update check: {e}"),
                manual,
                retry_info: None,
            };
        }
    }

    /// Starts downloading, extracting, and atomically installing `info`.
    pub fn start_update(&mut self, info: UpdateInfo) {
        if self.is_busy() {
            return;
        }
        let Some(asset) = info.asset.clone() else {
            self.state = UpdateState::Failed {
                message: format!("No prebuilt package for this platform in {} yet.", info.tag_name),
                manual: true,
                retry_info: Some(info),
            };
            return;
        };
        self.banner_dismissed = false;
        self.manual_request = true;
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        self.pending_install = Some(info.clone());
        let total = asset.size;
        self.state = UpdateState::Downloading {
            info: info.clone(),
            downloaded: 0,
            total,
        };
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let info_for_thread = info.clone();
        let spawn = std::thread::Builder::new().name("auto-updater".into()).spawn(move || {
            let res = download_and_install(&info_for_thread, &asset, cancel, &tx);
            let _ = tx.send(WorkerEvent::InstallFinished(res));
        });
        if let Err(e) = spawn {
            self.rx = None;
            self.pending_install = None;
            self.state = UpdateState::Failed {
                message: format!("Could not start updater: {e}"),
                manual: true,
                retry_info: Some(info),
            };
        }
    }

    /// Cancels an active download (no-op once atomic installation has started).
    pub fn cancel_download(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Polls background worker events. Returns `true` while active work needs redraws.
    pub fn poll(&mut self, auto_update: bool) -> bool {
        let mut trigger_auto: Option<UpdateInfo> = None;
        let mut disconnect = false;

        if let Some(rx) = &self.rx {
            loop {
                match rx.try_recv() {
                    Ok(WorkerEvent::CheckFinished(result)) => {
                        disconnect = true;
                        let manual = self.manual_request;
                        match result {
                            Ok(CheckOutcome::UpToDate(latest)) => {
                                self.state = UpdateState::UpToDate { latest, manual };
                            }
                            Ok(CheckOutcome::Available(info)) => {
                                log::info!(
                                    "Update available: {} -> {} (asset: {})",
                                    CURRENT_VERSION,
                                    info.tag_name,
                                    info.asset.as_ref().map_or("none", |a| a.name.as_str())
                                );
                                if auto_update
                                    && info.asset.is_some()
                                    && self.auto_started_for_tag.as_deref() != Some(info.tag_name.as_str())
                                {
                                    self.auto_started_for_tag = Some(info.tag_name.clone());
                                    trigger_auto = Some(info.clone());
                                }
                                self.state = UpdateState::Available(info);
                            }
                            Err(message) => {
                                log::info!("Update check skipped/failed: {message}");
                                self.state = UpdateState::Failed {
                                    message,
                                    manual,
                                    retry_info: None,
                                };
                            }
                        }
                        break;
                    }
                    Ok(WorkerEvent::DownloadProgress { downloaded, total }) => {
                        if let UpdateState::Downloading { info, .. } = &self.state {
                            self.state = UpdateState::Downloading {
                                info: info.clone(),
                                downloaded,
                                total,
                            };
                        }
                    }
                    Ok(WorkerEvent::Installing) => {
                        if let Some(info) = self.pending_install.clone() {
                            self.state = UpdateState::Installing { info };
                        }
                    }
                    Ok(WorkerEvent::InstallFinished(result)) => {
                        disconnect = true;
                        let retry_info = self.pending_install.take();
                        match result {
                            Ok((version, exe_path)) => {
                                log::info!("Updated binary installed at {} (v{version}) — restarting automatically", exe_path.display());
                                self.auto_relaunch_pending = Some(exe_path.clone());
                                self.state = UpdateState::ReadyToRestart { version, exe_path };
                            }
                            Err(message) if message == "Update cancelled." => {
                                if let Some(info) = retry_info {
                                    self.state = UpdateState::Available(info);
                                } else {
                                    self.state = UpdateState::Idle;
                                }
                            }
                            Err(message) => {
                                log::warn!("Auto-update failed: {message}");
                                self.state = UpdateState::Failed {
                                    message,
                                    manual: true,
                                    retry_info,
                                };
                            }
                        }
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnect = true;
                        if self.is_busy() {
                            self.state = UpdateState::Failed {
                                message: "Update worker stopped unexpectedly.".to_owned(),
                                manual: self.manual_request,
                                retry_info: self.pending_install.take(),
                            };
                        }
                        break;
                    }
                }
            }
        }
        if disconnect {
            self.rx = None;
        }
        if let Some(info) = trigger_auto {
            self.start_update(info);
        }
        self.is_busy()
    }
}

/// Removes leftover `.old` backup binaries or partial download files next to the
/// running executable after a previous automatic update.
pub fn cleanup_previous_binary() {
    let Ok(exe) = resolved_current_exe() else { return };
    for candidate in backup_cleanup_paths(&exe) {
        if candidate.is_file() {
            let _ = fs::remove_file(&candidate);
        }
    }
}

/// Relaunches the newly installed binary preserving user CLI flags (e.g. `--game-dir`).
pub fn relaunch_updated(exe_path: &Path) -> Result<(), String> {
    let args = forwarded_relaunch_args(std::env::args_os().skip(1));
    let mut cmd = Command::new(exe_path);
    cmd.args(&args);
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not relaunch {}: {e}", exe_path.display()))
}

fn forwarded_relaunch_args(raw: impl IntoIterator<Item = OsString>) -> Vec<OsString> {
    let mut out = Vec::new();
    let mut iter = raw.into_iter();
    while let Some(arg) = iter.next() {
        let s = arg.to_string_lossy();
        match s.as_ref() {
            // Strip one-shot dev/capture arguments so relaunched game opens normally.
            "--screenshot" | "--wait" | "--era-transition" | "--dev-update-banner" => {
                let _ = iter.next();
            }
            _ => out.push(arg),
        }
    }
    out
}

fn resolved_current_exe() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("Cannot locate running executable: {e}"))?;
    Ok(fs::canonicalize(&exe).unwrap_or(exe))
}

fn backup_cleanup_paths(exe: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(dir) = exe.parent() else { return out };
    let Some(name) = exe.file_name().and_then(|n| n.to_str()) else { return out };
    out.push(dir.join(format!("{name}.old")));
    out.push(dir.join(format!(".{name}.update.new")));
    out.push(dir.join(format!(".{name}.update.part")));
    out
}

fn current_platform_archive_hint() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows-x86_64.zip"
    } else if cfg!(target_os = "macos") {
        if cfg!(target_arch = "aarch64") {
            "macos-arm64.tar.gz"
        } else {
            "macos-x86_64.tar.gz"
        }
    } else if cfg!(target_arch = "aarch64") {
        "linux-aarch64.tar.gz"
    } else {
        "linux-x86_64.tar.gz"
    }
}

fn current_platform_key() -> (&'static str, &'static str) {
    let os = if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let arch = if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        "x86_64"
    };
    (os, arch)
}

fn target_binary_filename(os: &str) -> &'static str {
    if os == "windows" {
        "remaster-havoc.exe"
    } else {
        "remaster-havoc"
    }
}

// ---- GitHub Releases / Tags API parsing ----

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

fn check_github_for_update() -> Result<CheckOutcome, String> {
    let current = SemVer::parse(CURRENT_VERSION).ok_or_else(|| format!("Invalid local version {CURRENT_VERSION}"))?;
    let (os, arch) = current_platform_key();

    // 1. Primary: `/releases/latest` (non-draft, non-prerelease).
    let latest_resp = http_get_text(API_LATEST_RELEASE, 12)?;
    if latest_resp.status == 200 {
        let rel: GhRelease = serde_json::from_str(&latest_resp.body)
            .map_err(|e| format!("Invalid GitHub release response: {e}"))?;
        return evaluate_releases(&current, &[rel], os, arch);
    }
    if latest_resp.status == 403 || latest_resp.status == 429 {
        return Err("GitHub API rate limit reached — try again later.".to_owned());
    }
    if latest_resp.status != 404 {
        return Err(format!("GitHub returned HTTP {}.", latest_resp.status));
    }

    // 2. Fallback: `/releases` list (covers repos with only prereleases or draft checks).
    // Note: intentionally do NOT fall back to raw `/tags` — an unpublished tag while CI is
    // still compiling has no downloadable release archives yet and would force a browser redirect.
    let list_resp = http_get_text(API_RELEASES_LIST, 12)?;
    if list_resp.status == 200 {
        let rels: Vec<GhRelease> = serde_json::from_str(&list_resp.body)
            .map_err(|e| format!("Invalid GitHub releases list: {e}"))?;
        if !rels.is_empty() {
            return evaluate_releases(&current, &rels, os, arch);
        }
    }

    Ok(CheckOutcome::UpToDate(None))
}

fn evaluate_releases(current: &SemVer, releases: &[GhRelease], os: &str, arch: &str) -> Result<CheckOutcome, String> {
    let mut best_stable: Option<(&GhRelease, SemVer)> = None;
    let mut best_any: Option<(&GhRelease, SemVer)> = None;
    for r in releases {
        if r.draft {
            continue;
        }
        let Some(ver) = SemVer::parse(&r.tag_name) else { continue };
        if best_any.as_ref().is_none_or(|(_, b)| ver > *b) {
            best_any = Some((r, ver.clone()));
        }
        if !r.prerelease && best_stable.as_ref().is_none_or(|(_, b)| ver > *b) {
            best_stable = Some((r, ver));
        }
    }
    let Some((rel, ver)) = best_stable.or(best_any) else {
        return Ok(CheckOutcome::UpToDate(None));
    };
    if ver <= *current {
        return Ok(CheckOutcome::UpToDate(Some(format!("v{}", ver.display_clean()))));
    }
    let html_url = if rel.html_url.is_empty() {
        format!("{RELEASES_PAGE_URL}/tag/{}", rel.tag_name)
    } else {
        rel.html_url.clone()
    };
    let asset = pick_platform_asset(&rel.assets, os, arch);
    let summary = summarize_release_notes(rel.body.as_deref().unwrap_or(""));
    Ok(CheckOutcome::Available(UpdateInfo {
        version: ver,
        tag_name: rel.tag_name.clone(),
        html_url,
        summary,
        asset,
    }))
}

fn pick_platform_asset(assets: &[GhAsset], os: &str, arch: &str) -> Option<ReleaseAsset> {
    for a in assets {
        if !is_allowed_download_url(&a.browser_download_url) {
            continue;
        }
        let lower = a.name.to_ascii_lowercase();
        let kind = if os == "windows" {
            if !lower.ends_with(".zip") {
                continue;
            }
            ArchiveKind::Zip
        } else {
            if !lower.ends_with(".tar.gz") && !lower.ends_with(".tgz") {
                continue;
            }
            ArchiveKind::TarGz
        };
        let os_ok = match os {
            "windows" => lower.contains("windows") || lower.contains("win64") || lower.contains("win32"),
            "macos" => lower.contains("macos") || lower.contains("darwin") || lower.contains("apple"),
            _ => lower.contains("linux"),
        };
        if !os_ok {
            continue;
        }
        let arch_ok = match arch {
            "aarch64" => lower.contains("arm64") || lower.contains("aarch64"),
            _ => lower.contains("x86_64") || lower.contains("amd64") || lower.contains("x64"),
        };
        if !arch_ok {
            continue;
        }
        return Some(ReleaseAsset {
            name: a.name.clone(),
            download_url: a.browser_download_url.clone(),
            size: a.size,
            kind,
        });
    }
    None
}

fn is_allowed_download_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else { return false };
    let host = rest.split('/').next().unwrap_or("");
    matches!(
        host,
        "github.com" | "objects.githubusercontent.com" | "release-assets.githubusercontent.com" | "codeload.github.com"
    )
}

fn summarize_release_notes(body: &str) -> String {
    let mut lines = Vec::new();
    for raw in body.lines() {
        let s = raw.trim();
        if s.is_empty() || s.starts_with("<!--") || s.starts_with("**Full Changelog**") {
            continue;
        }
        let cleaned = s
            .trim_start_matches('#')
            .trim_start_matches(['-', '*', '•'])
            .trim();
        if cleaned.is_empty() {
            continue;
        }
        lines.push(cleaned);
        if lines.len() >= 2 {
            break;
        }
    }
    let joined = lines.join(" · ");
    if joined.chars().count() > 180 {
        let short: String = joined.chars().take(177).collect();
        format!("{short}…")
    } else {
        joined
    }
}

// ---- Download, Archive Extraction & Atomic Self-Replace ----

fn download_and_install(
    info: &UpdateInfo,
    asset: &ReleaseAsset,
    cancel: Arc<AtomicBool>,
    tx: &Sender<WorkerEvent>,
) -> Result<(String, PathBuf), String> {
    if !is_allowed_download_url(&asset.download_url) {
        return Err("Refusing to download from untrusted host.".to_owned());
    }
    let exe_path = resolved_current_exe()?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| "Cannot determine installation directory.".to_owned())?;
    let exe_name = exe_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Invalid executable filename.".to_owned())?;

    // Verify installation directory is writable before downloading ~10 MB.
    let probe_path = exe_dir.join(format!(".{exe_name}.update.probe"));
    File::create(&probe_path)
        .and_then(|_| fs::remove_file(&probe_path))
        .map_err(|e| {
            format!(
                "Cannot write to {} ({e}). Download the update manually from GitHub.",
                exe_dir.display()
            )
        })?;

    let part_path = exe_dir.join(format!(".{exe_name}.update.part"));
    let staged_path = exe_dir.join(format!(".{exe_name}.update.new"));
    let _ = fs::remove_file(&part_path);
    let _ = fs::remove_file(&staged_path);

    let dl_res = http_download_file(&asset.download_url, &part_path, asset.size, &cancel, |downloaded, total| {
        let _ = tx.send(WorkerEvent::DownloadProgress { downloaded, total });
    });
    if let Err(e) = dl_res {
        let _ = fs::remove_file(&part_path);
        return Err(e);
    }

    let _ = tx.send(WorkerEvent::Installing);
    let (os, _) = current_platform_key();
    let want_bin = target_binary_filename(os);

    let extract_res = (|| -> Result<(), String> {
        let archive_bytes = fs::read(&part_path).map_err(|e| format!("Could not read downloaded archive: {e}"))?;
        let bin_bytes = match asset.kind {
            ArchiveKind::TarGz => extract_binary_from_targz(&archive_bytes, want_bin)?,
            ArchiveKind::Zip => extract_binary_from_zip(&archive_bytes, want_bin)?,
        };
        validate_binary_payload(&bin_bytes, os)?;
        write_executable_file(&staged_path, &bin_bytes)?;
        replace_executable_atomic(&exe_path, &staged_path)
    })();

    let _ = fs::remove_file(&part_path);
    if let Err(e) = extract_res {
        let _ = fs::remove_file(&staged_path);
        return Err(e);
    }

    Ok((info.version.display_clean(), exe_path))
}

fn validate_binary_payload(bytes: &[u8], os: &str) -> Result<(), String> {
    let len = bytes.len() as u64;
    if len < MIN_BINARY_BYTES || len > MAX_BINARY_BYTES {
        return Err(format!("Downloaded binary has unexpected size ({len} bytes)."));
    }
    let valid_magic = match os {
        "windows" => bytes.starts_with(b"MZ"),
        "macos" => {
            bytes.starts_with(&[0xCF, 0xFA, 0xED, 0xFE])
                || bytes.starts_with(&[0xCE, 0xFA, 0xED, 0xFE])
                || bytes.starts_with(&[0xCA, 0xFE, 0xBA, 0xBE])
                || bytes.starts_with(&[0xFE, 0xED, 0xFA, 0xCF])
        }
        _ => bytes.starts_with(b"\x7fELF"),
    };
    if !valid_magic {
        return Err("Downloaded binary failed executable header verification.".to_owned());
    }
    Ok(())
}

fn write_executable_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("Could not create {}: {e}", path.display()))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| format!("Could not write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(path, perms).map_err(|e| format!("Could not chmod {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Atomically swaps `staged_path` into `exe_path`, keeping a `.old` backup while
/// moving so both POSIX and Windows (which allows renaming a running `.exe`) stay safe.
fn replace_executable_atomic(exe_path: &Path, staged_path: &Path) -> Result<(), String> {
    let dir = exe_path
        .parent()
        .ok_or_else(|| "Executable has no parent directory.".to_owned())?;
    let name = exe_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Executable filename is not valid UTF-8.".to_owned())?;
    let backup = dir.join(format!("{name}.old"));
    let _ = fs::remove_file(&backup);

    fs::rename(exe_path, &backup).map_err(|e| format!("Could not move current binary aside: {e}"))?;
    if let Err(e) = fs::rename(staged_path, exe_path) {
        // Roll back immediately so the installation is never left broken.
        let _ = fs::rename(&backup, exe_path);
        return Err(format!("Could not install updated binary: {e}"));
    }
    // On Unix we can unlink the backup right away (running process keeps its inode).
    // On Windows the running process still holds `.old` open; `cleanup_previous_binary()` removes it next launch.
    #[cfg(unix)]
    {
        let _ = fs::remove_file(&backup);
    }
    Ok(())
}

fn is_safe_archive_match(entry_name: &str, want_filename: &str) -> bool {
    let normalized = entry_name.replace('\\', "/");
    let trimmed = normalized.trim_start_matches("./");
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.ends_with('/') {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.iter().any(|&p| p == "..") {
        return false;
    }
    parts
        .last()
        .is_some_and(|last| last.eq_ignore_ascii_case(want_filename))
}

/// Extracts `want_filename` from a `.tar.gz` archive in pure Rust (POSIX ustar + GNU LongLink).
fn extract_binary_from_targz(gz_bytes: &[u8], want_filename: &str) -> Result<Vec<u8>, String> {
    let mut decoder = GzDecoder::new(Cursor::new(gz_bytes));
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;

    loop {
        if !read_exact_or_eof(&mut decoder, &mut header).map_err(|e| format!("Corrupt .tar.gz archive: {e}"))? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let size = parse_tar_size(&header[124..136])
            .ok_or_else(|| "Corrupt tar entry size in release archive.".to_owned())?;
        let typeflag = header[156];
        let padded = (size + 511) & !511;

        if typeflag == b'L' {
            // GNU LongLink path for the next entry.
            if size > 64 * 1024 {
                return Err("Tar long filename exceeds limit.".to_owned());
            }
            let mut name_buf = vec![0u8; size as usize];
            decoder
                .read_exact(&mut name_buf)
                .map_err(|e| format!("Corrupt tar long name: {e}"))?;
            skip_exact(&mut decoder, padded - size).map_err(|e| format!("Corrupt tar padding: {e}"))?;
            let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            gnu_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).into_owned());
            continue;
        }

        let name = if let Some(long) = gnu_long_name.take() {
            long
        } else {
            let base = cstr_slice(&header[0..100]);
            let prefix = cstr_slice(&header[345..500]);
            if prefix.is_empty() {
                base.to_owned()
            } else {
                format!("{prefix}/{base}")
            }
        };

        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular && is_safe_archive_match(&name, want_filename) {
            if size > MAX_BINARY_BYTES {
                return Err(format!("Archive entry {name} exceeds size limit ({size} bytes)."));
            }
            let mut out = vec![0u8; size as usize];
            decoder
                .read_exact(&mut out)
                .map_err(|e| format!("Corrupt binary data in .tar.gz: {e}"))?;
            return Ok(out);
        }

        skip_exact(&mut decoder, padded).map_err(|e| format!("Corrupt .tar.gz stream: {e}"))?;
    }

    Err(format!("Archive did not contain expected binary '{want_filename}'."))
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match r.read(&mut buf[read..])? {
            0 if read == 0 => return Ok(false),
            0 => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated tar header")),
            n => read += n,
        }
    }
    Ok(true)
}

fn skip_exact(r: &mut impl Read, mut remaining: u64) -> io::Result<()> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let chunk = (remaining as usize).min(scratch.len());
        r.read_exact(&mut scratch[..chunk])?;
        remaining -= chunk as u64;
    }
    Ok(())
}

fn cstr_slice(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("").trim()
}

fn parse_tar_size(field: &[u8]) -> Option<u64> {
    if field.first().is_some_and(|&b| b & 0x80 != 0) {
        let mut v = u64::from(field[0] & 0x7f);
        for &b in &field[1..] {
            v = v.checked_shl(8)?.checked_add(u64::from(b))?;
        }
        return Some(v);
    }
    let s = cstr_slice(field);
    if s.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(s, 8).ok()
}

/// Extracts `want_filename` from a `.zip` archive in pure Rust using the Central Directory,
/// verifying both exact uncompressed length and IEEE CRC32.
pub(crate) fn extract_binary_from_zip(zip: &[u8], want_filename: &str) -> Result<Vec<u8>, String> {
    const EOCD_SIG: u32 = 0x0605_4b50;
    const CD_SIG: u32 = 0x0201_4b50;
    const LFH_SIG: u32 = 0x0403_4b50;

    if zip.len() < 22 {
        return Err("Downloaded .zip archive is too small.".to_owned());
    }
    let search_start = zip.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for i in (search_start..=zip.len() - 22).rev() {
        if read_u32_le(zip, i) == Some(EOCD_SIG) {
            let comment_len = read_u16_le(zip, i + 20).unwrap_or(0) as usize;
            if i + 22 + comment_len == zip.len() {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Invalid .zip archive (missing central directory).".to_owned())?;
    let entry_count = read_u16_le(zip, eocd + 10).ok_or("Corrupt ZIP entry count.")? as usize;
    let cd_offset = read_u32_le(zip, eocd + 16).ok_or("Corrupt ZIP central directory offset.")? as usize;

    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if read_u32_le(zip, pos) != Some(CD_SIG) {
            return Err("Corrupt ZIP central directory entry.".to_owned());
        }
        let method = read_u16_le(zip, pos + 10).ok_or("Corrupt ZIP method.")?;
        let expected_crc = read_u32_le(zip, pos + 16).ok_or("Corrupt ZIP CRC.")?;
        let comp_size = read_u32_le(zip, pos + 20).ok_or("Corrupt ZIP compressed size.")? as usize;
        let uncomp_size = read_u32_le(zip, pos + 24).ok_or("Corrupt ZIP uncompressed size.")? as usize;
        let name_len = read_u16_le(zip, pos + 28).ok_or("Corrupt ZIP name len.")? as usize;
        let extra_len = read_u16_le(zip, pos + 30).ok_or("Corrupt ZIP extra len.")? as usize;
        let comment_len = read_u16_le(zip, pos + 32).ok_or("Corrupt ZIP comment len.")? as usize;
        let lfh_offset = read_u32_le(zip, pos + 42).ok_or("Corrupt ZIP local offset.")? as usize;

        let name_end = pos + 46 + name_len;
        if name_end > zip.len() {
            return Err("Corrupt ZIP filename slice.".to_owned());
        }
        let name = String::from_utf8_lossy(&zip[pos + 46..name_end]);
        pos = name_end + extra_len + comment_len;

        if !is_safe_archive_match(&name, want_filename) {
            continue;
        }
        if uncomp_size as u64 > MAX_BINARY_BYTES {
            return Err(format!("ZIP entry {name} exceeds size limit ({uncomp_size} bytes)."));
        }
        if read_u32_le(zip, lfh_offset) != Some(LFH_SIG) {
            return Err("Corrupt ZIP local file header.".to_owned());
        }
        let lfh_name_len = read_u16_le(zip, lfh_offset + 26).ok_or("Corrupt ZIP LFH name len.")? as usize;
        let lfh_extra_len = read_u16_le(zip, lfh_offset + 28).ok_or("Corrupt ZIP LFH extra len.")? as usize;
        let data_start = lfh_offset + 30 + lfh_name_len + lfh_extra_len;
        let data_end = data_start.checked_add(comp_size).ok_or("ZIP data overflow.")?;
        if data_end > zip.len() {
            return Err("Truncated ZIP entry payload.".to_owned());
        }
        let payload = &zip[data_start..data_end];
        let out = match method {
            0 => payload.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(payload);
                let mut buf = Vec::with_capacity(uncomp_size);
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("Failed to decompress ZIP entry {name}: {e}"))?;
                buf
            }
            other => return Err(format!("Unsupported ZIP compression method {other} for {name}.")),
        };
        if out.len() != uncomp_size {
            return Err(format!(
                "ZIP entry {name} size mismatch (expected {uncomp_size}, got {}).",
                out.len()
            ));
        }
        let actual_crc = crc32_ieee(&out);
        if actual_crc != expected_crc {
            return Err(format!(
                "ZIP entry {name} CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})."
            ));
        }
        return Ok(out);
    }

    Err(format!("Archive did not contain expected binary '{want_filename}'."))
}

fn read_u16_le(data: &[u8], off: usize) -> Option<u16> {
    let slice: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    let slice: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---- Cross-platform native HTTPS helpers (zero C/OpenSSL dependencies) ----

struct HttpResponse {
    status: u16,
    body: String,
}

fn configure_hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn http_get_text(url: &str, timeout_secs: u64) -> Result<HttpResponse, String> {
    let ua = format!("Remaster-Havoc/{CURRENT_VERSION}");
    let curl_bin = if cfg!(target_os = "windows") { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl_bin);
    configure_hidden(&mut cmd);
    cmd.args([
        "-sS",
        "-L",
        "--connect-timeout",
        "10",
        "--max-time",
        &timeout_secs.to_string(),
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        &format!("User-Agent: {ua}"),
        "-w",
        "\n%{http_code}",
        url,
    ]);
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let raw = String::from_utf8_lossy(&out.stdout);
            if let Some((body, code_str)) = raw.rsplit_once('\n') {
                if let Ok(status) = code_str.trim().parse::<u16>() {
                    return Ok(HttpResponse {
                        status,
                        body: body.to_owned(),
                    });
                }
            }
            Err("Could not parse HTTP response.".to_owned())
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            // On Windows, try PowerShell fallback if curl.exe hits TLS/proxy issues.
            #[cfg(target_os = "windows")]
            if let Ok(resp) = http_get_text_powershell(url, &ua, timeout_secs) {
                return Ok(resp);
            }
            if stderr.is_empty() {
                Err("Could not reach GitHub (offline).".to_owned())
            } else {
                Err(format!("Could not reach GitHub: {stderr}"))
            }
        }
        Err(_) => {
            #[cfg(target_os = "windows")]
            {
                http_get_text_powershell(url, &ua, timeout_secs)
            }
            #[cfg(not(target_os = "windows"))]
            {
                http_get_text_wget(url, &ua, timeout_secs)
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn http_get_text_wget(url: &str, ua: &str, timeout_secs: u64) -> Result<HttpResponse, String> {
    let out = Command::new("wget")
        .args([
            "-qO-",
            &format!("--timeout={timeout_secs}"),
            "--header=Accept: application/vnd.github+json",
            &format!("--user-agent={ua}"),
            url,
        ])
        .output()
        .map_err(|_| "Neither curl nor wget is installed for update checks.".to_owned())?;
    if out.status.success() {
        Ok(HttpResponse {
            status: 200,
            body: String::from_utf8_lossy(&out.stdout).into_owned(),
        })
    } else if out.status.code() == Some(8) {
        // GNU wget exit code 8 = server error (e.g. 404).
        Ok(HttpResponse {
            status: 404,
            body: String::new(),
        })
    } else {
        Err("Could not reach GitHub (offline).".to_owned())
    }
}

#[cfg(target_os = "windows")]
fn http_get_text_powershell(url: &str, ua: &str, timeout_secs: u64) -> Result<HttpResponse, String> {
    let script = format!(
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
         try {{ \
           $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec {timeout_secs} \
                -Headers @{{ 'Accept'='application/vnd.github+json'; 'User-Agent'='{ua}' }} \
                -Uri '{url}'; \
           Write-Output $r.Content; \
           Write-Output ('__STATUS__:' + [int]$r.StatusCode) \
         }} catch {{ \
           if ($_.Exception.Response) {{ \
             Write-Output ('__STATUS__:' + [int]$_.Exception.Response.StatusCode) \
           }} else {{ exit 1 }} \
         }}",
        ua = ua.replace('\'', "''"),
        url = url.replace('\'', "''"),
    );
    let mut cmd = Command::new("powershell");
    configure_hidden(&mut cmd);
    let out = cmd
        .args(["-NoProfile", "-Command", &script])
        .output()
        .map_err(|e| format!("Could not invoke PowerShell: {e}"))?;
    if !out.status.success() {
        return Err("Could not reach GitHub (offline).".to_owned());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    if let Some((body, tail)) = text.rsplit_once("__STATUS__:") {
        if let Ok(status) = tail.trim().parse::<u16>() {
            return Ok(HttpResponse {
                status,
                body: body.to_owned(),
            });
        }
    }
    Err("Could not parse PowerShell HTTP response.".to_owned())
}

fn http_download_file(
    url: &str,
    dest: &Path,
    total_hint: u64,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, u64),
) -> Result<(), String> {
    let ua = format!("Remaster-Havoc/{CURRENT_VERSION}");
    let curl_bin = if cfg!(target_os = "windows") { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl_bin);
    configure_hidden(&mut cmd);
    cmd.args([
        "-fSL",
        "--connect-timeout",
        "15",
        "--max-time",
        "600",
        "-H",
        &format!("User-Agent: {ua}"),
        "-o",
    ])
    .arg(dest)
    .arg(url)
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => spawn_fallback_download(url, dest, &ua)?,
    };

    wait_download_child(child, dest, total_hint, cancel, &mut on_progress)
}

fn spawn_fallback_download(url: &str, dest: &Path, ua: &str) -> Result<std::process::Child, String> {
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
             Invoke-WebRequest -UseBasicParsing -Headers @{{ 'User-Agent'='{ua}' }} -Uri '{url}' -OutFile '{dest}'",
            ua = ua.replace('\'', "''"),
            url = url.replace('\'', "''"),
            dest = dest.display().to_string().replace('\'', "''"),
        );
        let mut cmd = Command::new("powershell");
        configure_hidden(&mut cmd);
        cmd.args(["-NoProfile", "-Command", &script])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Could not start download: {e}"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Command::new("wget")
            .args(["-q", "--timeout=30", &format!("--user-agent={ua}"), "-O"])
            .arg(dest)
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| "Neither curl nor wget is installed to download updates.".to_owned())
    }
}

fn wait_download_child(
    mut child: std::process::Child,
    dest: &Path,
    total_hint: u64,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(u64, u64),
) -> Result<(), String> {
    let mut last_reported = u64::MAX;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Update cancelled.".to_owned());
        }
        let downloaded = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        if downloaded != last_reported {
            last_reported = downloaded;
            on_progress(downloaded, total_hint.max(downloaded));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let final_len = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
                on_progress(final_len, total_hint.max(final_len));
                if status.success() && final_len > 0 {
                    return Ok(());
                }
                let mut stderr = String::new();
                if let Some(mut err) = child.stderr.take() {
                    let _ = err.read_to_string(&mut stderr);
                }
                let clean = stderr.trim();
                return Err(if clean.is_empty() {
                    "Download failed.".to_owned()
                } else {
                    format!("Download failed: {clean}")
                });
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(80)),
            Err(e) => return Err(format!("Download monitor error: {e}")),
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / MIB)
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::{DeflateEncoder, GzEncoder};
    use flate2::Compression;

    #[test]
    fn semver_parsing_and_ordering_handle_prefixes_and_prereleases() {
        let v110 = SemVer::parse("v1.1.0").unwrap();
        let v120 = SemVer::parse("1.2.0").unwrap();
        let v1100 = SemVer::parse("v1.10.0").unwrap();
        let v120_rc1 = SemVer::parse("v1.2.0-rc.1").unwrap();
        let v120_rc2 = SemVer::parse("v1.2.0-rc.2").unwrap();

        assert!(v110 < v120);
        assert!(v120 < v1100);
        assert!(v120_rc1 < v120_rc2);
        assert!(v120_rc2 < v120);
        assert_eq!(SemVer::parse("v1.2").unwrap(), v120);
        assert!(SemVer::parse("not-a-version").is_none());
        assert!(SemVer::parse("v1.2.3.4").is_none());
    }

    #[test]
    fn release_evaluation_matches_platform_assets_and_blocks_untrusted_hosts() {
        let json = r###"{
            "tag_name": "v1.2.0",
            "draft": false,
            "prerelease": false,
            "html_url": "https://github.com/JaChriCaeTob/remaster-havoc/releases/tag/v1.2.0",
            "body": "## What's New\n- Fixed Swamp_60 indoor caustics\n- Added automatic updater\n**Full Changelog**: https://example.com",
            "assets": [
                {
                    "name": "remaster-havoc-1.2.0-linux-x86_64.tar.gz",
                    "browser_download_url": "https://github.com/JaChriCaeTob/remaster-havoc/releases/download/v1.2.0/remaster-havoc-1.2.0-linux-x86_64.tar.gz",
                    "size": 9500000
                },
                {
                    "name": "remaster-havoc-1.2.0-windows-x86_64.zip",
                    "browser_download_url": "https://github.com/JaChriCaeTob/remaster-havoc/releases/download/v1.2.0/remaster-havoc-1.2.0-windows-x86_64.zip",
                    "size": 10200000
                },
                {
                    "name": "remaster-havoc-1.2.0-macos-arm64.tar.gz",
                    "browser_download_url": "https://evil.example.com/remaster-havoc-1.2.0-macos-arm64.tar.gz",
                    "size": 9100000
                }
            ]
        }"###;
        let rel: GhRelease = serde_json::from_str(json).unwrap();
        let current = SemVer::parse("1.1.0").unwrap();

        match evaluate_releases(&current, &[rel], "linux", "x86_64").unwrap() {
            CheckOutcome::Available(info) => {
                assert_eq!(info.tag_name, "v1.2.0");
                let asset = info.asset.expect("linux x86_64 asset");
                assert_eq!(asset.kind, ArchiveKind::TarGz);
                assert_eq!(asset.size, 9_500_000);
                assert!(info.summary.contains("Fixed Swamp_60 indoor caustics"));
            }
            _ => panic!("expected update available for linux"),
        }

        let rel2: GhRelease = serde_json::from_str(json).unwrap();
        match evaluate_releases(&current, &[rel2], "windows", "x86_64").unwrap() {
            CheckOutcome::Available(info) => {
                let asset = info.asset.expect("windows x86_64 asset");
                assert_eq!(asset.kind, ArchiveKind::Zip);
                assert_eq!(asset.name, "remaster-havoc-1.2.0-windows-x86_64.zip");
            }
            _ => panic!("expected update available for windows"),
        }

        let rel3: GhRelease = serde_json::from_str(json).unwrap();
        match evaluate_releases(&current, &[rel3], "macos", "aarch64").unwrap() {
            CheckOutcome::Available(info) => {
                assert!(info.asset.is_none(), "untrusted download host must be rejected");
            }
            _ => panic!("expected update available without untrusted asset"),
        }

        // Local version equal or newer must report UpToDate (never downgrade).
        let rel4: GhRelease = serde_json::from_str(json).unwrap();
        let newer_local = SemVer::parse("1.3.0").unwrap();
        assert!(matches!(
            evaluate_releases(&newer_local, &[rel4], "linux", "x86_64").unwrap(),
            CheckOutcome::UpToDate(Some(_))
        ));
    }

    fn make_tar_entry(name: &str, data: &[u8]) -> Vec<u8> {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        let size_oct = format!("{:011o}\0", data.len());
        hdr[124..136].copy_from_slice(size_oct.as_bytes());
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[148..156].fill(b' ');
        let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let cksum = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(cksum.as_bytes());

        let mut out = Vec::with_capacity(512 + ((data.len() + 511) & !511));
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        while out.len() % 512 != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn targz_extractor_finds_binary_and_rejects_path_traversal() {
        let mut fake_elf = vec![0u8; 20 * 1024];
        fake_elf[..4].copy_from_slice(b"\x7fELF");
        fake_elf[1234] = 0xAB;

        let mut tar_data = Vec::new();
        tar_data.extend_from_slice(&make_tar_entry("../remaster-havoc", b"EVIL"));
        tar_data.extend_from_slice(&make_tar_entry("remaster-havoc-1.2.0-linux-x86_64/README.txt", b"hello"));
        tar_data.extend_from_slice(&make_tar_entry("remaster-havoc-1.2.0-linux-x86_64/remaster-havoc", &fake_elf));
        tar_data.extend_from_slice(&[0u8; 1024]);

        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&tar_data).unwrap();
        let gz = enc.finish().unwrap();

        let extracted = extract_binary_from_targz(&gz, "remaster-havoc").unwrap();
        assert_eq!(extracted, fake_elf);
        validate_binary_payload(&extracted, "linux").unwrap();
    }

    fn build_single_file_zip(name: &str, data: &[u8], corrupt_crc: bool) -> Vec<u8> {
        let mut comp = DeflateEncoder::new(Vec::new(), Compression::fast());
        comp.write_all(data).unwrap();
        let comp_bytes = comp.finish().unwrap();
        let crc = crc32_ieee(data) ^ if corrupt_crc { 1 } else { 0 };

        let mut zip = Vec::new();
        // Local file header (with size=0 like PowerShell streaming data descriptor to ensure CD is authoritative)
        zip.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes()); // version
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&8u16.to_le_bytes()); // deflate
        zip.extend_from_slice(&0u32.to_le_bytes()); // mod time/date
        zip.extend_from_slice(&0u32.to_le_bytes()); // crc in LFH zeroed
        zip.extend_from_slice(&0u32.to_le_bytes()); // comp size in LFH zeroed
        zip.extend_from_slice(&0u32.to_le_bytes()); // uncomp size in LFH zeroed
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(name.as_bytes());
        zip.extend_from_slice(&comp_bytes);

        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(comp_bytes.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        zip.extend_from_slice(name.as_bytes());
        let cd_size = zip.len() as u32 - cd_offset;

        // EOCD
        zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn zip_extractor_decompresses_windows_binary_and_verifies_crc32() {
        let mut fake_pe = vec![0x90u8; 20 * 1024];
        fake_pe[..2].copy_from_slice(b"MZ");
        fake_pe[4096] = 0x55;

        let ok_zip = build_single_file_zip("remaster-havoc-1.2.0-windows-x86_64/remaster-havoc.exe", &fake_pe, false);
        let extracted = extract_binary_from_zip(&ok_zip, "remaster-havoc.exe").unwrap();
        assert_eq!(extracted, fake_pe);
        validate_binary_payload(&extracted, "windows").unwrap();

        let bad_zip = build_single_file_zip("remaster-havoc-1.2.0-windows-x86_64/remaster-havoc.exe", &fake_pe, true);
        let err = extract_binary_from_zip(&bad_zip, "remaster-havoc.exe").unwrap_err();
        assert!(err.contains("CRC32 mismatch"), "expected CRC32 failure, got: {err}");
    }

    #[test]
    fn atomic_replace_swaps_binary_cleanly() {
        let dir = std::env::temp_dir().join(format!("r3_updater_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("remaster-havoc");
        let staged = dir.join(".remaster-havoc.update.new");
        fs::write(&exe, b"old-binary").unwrap();
        fs::write(&staged, b"new-binary-v2").unwrap();

        replace_executable_atomic(&exe, &staged).unwrap();
        assert_eq!(fs::read(&exe).unwrap(), b"new-binary-v2");
        assert!(!staged.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn relaunch_args_preserve_game_dir_and_strip_dev_flags() {
        let raw = vec![
            OsString::from("--game-dir"),
            OsString::from("/games/rayman3"),
            OsString::from("--dev-update-banner"),
            OsString::from("1.2.0"),
            OsString::from("--screenshot"),
            OsString::from("/tmp/out.bmp"),
            OsString::from("--modern"),
        ];
        let kept = forwarded_relaunch_args(raw);
        assert_eq!(
            kept,
            vec![
                OsString::from("--game-dir"),
                OsString::from("/games/rayman3"),
                OsString::from("--modern"),
            ]
        );
    }
}
