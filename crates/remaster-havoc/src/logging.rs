//! Standard session logging to both stderr and a file in the app's data
//! directory (`~/.local/share/remaster-havoc/logs/latest.log` on Linux).
//!
//! Each launch rotates the prior `latest.log` to `previous.log` so the last
//! two sessions are always on disk for bug reports, and flushes every record
//! immediately so crashes and panics are preserved.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use log::{Log, Metadata, Record};

const DEFAULT_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn";

/// Default log file path (`<data_local_dir>/remaster-havoc/logs/latest.log`),
/// overridable via `RH_LOG_FILE`.
pub fn default_log_path() -> PathBuf {
    if let Ok(p) = std::env::var("RH_LOG_FILE") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("remaster-havoc").join("logs").join("latest.log")
}

/// Rotates an existing `latest.log` to `previous.log` beside it and creates a
/// fresh log file.
fn open_rotated(path: &Path) -> io::Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let prev = path.with_file_name("previous.log");
        let _ = fs::rename(path, prev);
    }
    File::create(path)
}

struct DualLogger {
    filter: env_logger::Logger,
    file: Option<Mutex<File>>,
    started: Instant,
}

impl DualLogger {
    fn format_line(&self, record: &Record<'_>) -> String {
        let secs = self.started.elapsed().as_secs_f64();
        format!("[{secs:8.3}s {:5} {}] {}\n", record.level(), record.target(), record.args())
    }
}

impl Log for DualLogger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.filter.enabled(metadata)
    }

    fn log(&self, record: &Record<'_>) {
        if !self.filter.matches(record) {
            return;
        }
        let line = self.format_line(record);
        let _ = io::stderr().write_all(line.as_bytes());
        if let Some(file) = &self.file {
            if let Ok(mut f) = file.lock() {
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
    }

    fn flush(&self) {
        let _ = io::stderr().flush();
        if let Some(file) = &self.file {
            if let Ok(mut f) = file.lock() {
                let _ = f.flush();
            }
        }
    }
}

use std::sync::atomic::{AtomicBool, Ordering};

/// Set to `true` during interactive GUI sessions so fatal startup errors and
/// panics display a native OS error dialog (especially critical on Windows where
/// `windows_subsystem = "windows"` hides stderr). Stays `false` in unit tests
/// and headless CLI modes (`--bench`, `--screenshot`, `--export-meshes`).
static INTERACTIVE_DIALOGS: AtomicBool = AtomicBool::new(false);

pub fn enable_error_dialogs() {
    INTERACTIVE_DIALOGS.store(true, Ordering::Relaxed);
}

/// Shows a native OS modal error box (Win32 `MessageBoxW` on Windows,
/// AppleScript critical alert on macOS, `zenity`/`kdialog` on Linux) when
/// interactive error dialogs are enabled.
pub fn show_fatal_error(title: &str, message: &str) {
    let log_path = default_log_path();
    let full = format!("{message}\n\nLog file:\n{}", log_path.display());
    log::error!("{title}: {message}");
    log::logger().flush();
    eprintln!("{title}: {full}");
    if !INTERACTIVE_DIALOGS.load(Ordering::Relaxed) {
        return;
    }
    show_native_error_box(title, &full);
}

fn show_native_error_box(title: &str, body: &str) {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBoxW(hwnd: *mut std::ffi::c_void, text: *const u16, caption: *const u16, utype: u32) -> i32;
        }
        const MB_OK: u32 = 0x0000_0000;
        const MB_ICONERROR: u32 = 0x0000_0010;
        let text_w: Vec<u16> = body.encode_utf16().chain([0]).collect();
        let title_w: Vec<u16> = title.encode_utf16().chain([0]).collect();
        unsafe {
            MessageBoxW(std::ptr::null_mut(), text_w.as_ptr(), title_w.as_ptr(), MB_OK | MB_ICONERROR);
        }
    }

    #[cfg(target_os = "macos")]
    {
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let script = format!("display alert \"{}\" message \"{}\" as critical", esc(title), esc(body));
        let _ = std::process::Command::new("osascript").args(["-e", &script]).status();
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return;
        }
        let ok = std::process::Command::new("zenity")
            .args(["--error", "--no-markup", "--title", title, "--text", body])
            .status()
            .is_ok();
        if !ok {
            let _ = std::process::Command::new("kdialog")
                .args(["--title", title, "--error", body])
                .status();
        }
    }
}

/// Initializes stderr + file logging and installs a panic hook that writes
/// panics into the log file and surfaces a native crash dialog during GUI play.
/// Returns the active log file path if opening it succeeded.
pub fn init() -> Option<PathBuf> {
    let filter = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_FILTER)).build();
    let max_level = filter.filter();
    let path = default_log_path();
    let (file, opened_path) = match open_rotated(&path) {
        Ok(f) => (Some(Mutex::new(f)), Some(path)),
        Err(e) => {
            eprintln!("could not open log file {}: {e}", path.display());
            (None, None)
        }
    };
    let logger = DualLogger { filter, file, started: Instant::now() };
    if log::set_boxed_logger(Box::new(logger)).is_ok() {
        log::set_max_level(max_level);
    }
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        log::error!("PANIC: {info}");
        log::logger().flush();
        if INTERACTIVE_DIALOGS.load(Ordering::Relaxed) {
            let msg = format!(
                "Remaster Havoc encountered an unexpected error and had to close.\n\n{info}\n\nLog file:\n{}",
                default_log_path().display()
            );
            show_native_error_box("Remaster Havoc — Crash Report", &msg);
        }
        prev_hook(info);
    }));
    if let Some(p) = &opened_path {
        log::info!("Remaster Havoc {} · log file: {}", env!("CARGO_PKG_VERSION"), p.display());
    }
    opened_path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_rotated_keeps_previous_session_log() {
        let dir = std::env::temp_dir().join(format!("remaster-havoc-log-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let latest = dir.join("latest.log");
        let previous = dir.join("previous.log");

        {
            let mut f = open_rotated(&latest).unwrap();
            writeln!(f, "session 1").unwrap();
        }
        assert!(latest.exists());
        assert!(!previous.exists());

        {
            let mut f = open_rotated(&latest).unwrap();
            writeln!(f, "session 2").unwrap();
        }
        assert_eq!(fs::read_to_string(&previous).unwrap().trim(), "session 1");
        assert_eq!(fs::read_to_string(&latest).unwrap().trim(), "session 2");

        let _ = fs::remove_dir_all(&dir);
    }
}
