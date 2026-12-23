//! Fullscreen Bink (`.bik`) video cutscene playback (Doctor Otto / Roméo / Art
//! Rytus interludes, intro/outro movies, and world transition FMVs).
//!
//! Uses system `ffmpeg` / `ffprobe` to decode Bink video (`yuv420p -> RGBA`)
//! and language-matched Bink audio (`binkaudio_rdft -> stereo f32 PCM`) into
//! `egui` + `cpal`. If `ffmpeg` or the `.bik` file is unavailable, [`VideoPlayer::open`]
//! logs a warning and returns `None` so level transitions continue seamlessly.

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use egui::{ColorImage, TextureHandle, TextureOptions};

/// Active streaming Bink video decoder + synchronized `cpal` audio stream.
pub struct VideoPlayer {
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    frame_rx: Receiver<Vec<u8>>,
    texture: Option<TextureHandle>,
    started: Option<Instant>,
    frames_shown: u64,
    finished: bool,
    stop: Arc<AtomicBool>,
    video_child: Arc<Mutex<Option<Child>>>,
    audio_child: Arc<Mutex<Option<Child>>>,
    _video_thread: Option<JoinHandle<()>>,
    _audio_thread: Option<JoinHandle<()>>,
    _audio_stream: Option<cpal::Stream>,
}

/// Resolves a `.bik` filename (e.g. `"menu10.bik"` or `"harry.bik"`) case-insensitively
/// under `<install_root>/videos/` or `<data_dir>/videos/`.
pub fn resolve_bik_path(data_dir: &Path, filename: &str) -> Option<PathBuf> {
    let want = filename.trim();
    if want.is_empty() {
        return None;
    }
    let mut dirs = Vec::new();
    if let Some(parent) = data_dir.parent() {
        dirs.push(parent.join("videos"));
        dirs.push(parent.join("Videos"));
        dirs.push(parent.join("VIDEOS"));
    }
    dirs.push(data_dir.join("videos"));
    dirs.push(data_dir.join("Videos"));
    for dir in dirs {
        let exact = dir.join(want);
        if exact.is_file() {
            return Some(exact);
        }
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.eq_ignore_ascii_case(want) && entry.path().is_file() {
                        return Some(entry.path());
                    }
                }
            }
        }
    }
    None
}

fn parse_fps(raw: &str) -> f64 {
    if let Some((a, b)) = raw.trim().split_once('/') {
        let num = a.trim().parse::<f64>().unwrap_or(25.0);
        let den = b.trim().parse::<f64>().unwrap_or(1.0);
        if num > 1.0 && den > 0.0 {
            return (num / den).clamp(5.0, 120.0);
        }
    }
    raw.trim().parse::<f64>().ok().filter(|&v| v > 1.0).unwrap_or(25.0)
}

/// Per-user folder where Remaster Havoc stores an automatically downloaded
/// `ffmpeg` + `ffprobe` pair when no system installation is found.
pub fn managed_ffmpeg_dir() -> Option<PathBuf> {
    dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .map(|d| d.join("remaster-havoc").join("ffmpeg"))
}

/// Resolves `ffmpeg` / `ffprobe` across bundled/managed folders, common Windows/macOS/Linux
/// installation directories, and system `PATH`.
pub fn resolve_tool_path(name: &str) -> PathBuf {
    // Android: ffmpeg/ffprobe viajan en jniLibs como libffmpeg.so / libffprobe.so
    // y R3_TOOLS_DIR apunta a la carpeta nativa de la app (ahí sí se puede ejecutar).
    if let Some(dir) = std::env::var_os("R3_TOOLS_DIR") {
        let candidate = PathBuf::from(dir).join(format!("lib{name}.so"));
        if candidate.is_file() {
            return candidate;
        }
    }
    let exe_name = if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_dirs.push(parent.to_path_buf());
            search_dirs.push(parent.join("ffmpeg"));
            search_dirs.push(parent.join("ffmpeg").join("bin"));
        }
    }
    if let Some(dir) = managed_ffmpeg_dir() {
        search_dirs.push(dir.clone());
        search_dirs.push(dir.join("bin"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = dirs::data_local_dir() {
            search_dirs.push(local.join("Microsoft").join("WinGet").join("Links"));
        }
        if let Some(home) = dirs::home_dir() {
            search_dirs.push(home.join("scoop").join("shims"));
        }
        search_dirs.push(PathBuf::from(r"C:\ProgramData\chocolatey\bin"));
        search_dirs.push(PathBuf::from(r"C:\ffmpeg\bin"));
        search_dirs.push(PathBuf::from(r"C:\Program Files\ffmpeg\bin"));
    }
    #[cfg(target_os = "macos")]
    {
        search_dirs.push(PathBuf::from("/opt/homebrew/bin"));
        search_dirs.push(PathBuf::from("/usr/local/bin"));
        search_dirs.push(PathBuf::from("/opt/local/bin"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(home) = dirs::home_dir() {
            search_dirs.push(home.join(".local").join("bin"));
        }
        search_dirs.push(PathBuf::from("/usr/local/bin"));
        search_dirs.push(PathBuf::from("/usr/bin"));
    }

    for dir in search_dirs {
        let cand = dir.join(&exe_name);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from(exe_name)
}

/// Checks whether both `ffmpeg` and `ffprobe` are runnable for `.bik` video cutscenes.
pub fn is_ffmpeg_available() -> bool {
    let ok = |name: &str| {
        tool_command(name)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    ok("ffmpeg") && ok("ffprobe")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfmpegInstallState {
    Idle,
    Working(String),
    Installed,
    Failed(String),
}

/// Background 1-click FFmpeg installer for Windows (official static essentials `.zip`)
/// and macOS (`brew install ffmpeg` when Homebrew is present).
pub struct FfmpegInstaller {
    pub state: FfmpegInstallState,
    rx: Option<Receiver<Result<(), String>>>,
}

impl FfmpegInstaller {
    pub fn new() -> Self {
        Self { state: FfmpegInstallState::Idle, rx: None }
    }

    pub fn is_busy(&self) -> bool {
        matches!(self.state, FfmpegInstallState::Working(_))
    }

    pub fn can_auto_install() -> bool {
        #[cfg(target_os = "windows")]
        {
            true
        }
        #[cfg(target_os = "macos")]
        {
            Path::new("/opt/homebrew/bin/brew").is_file() || Path::new("/usr/local/bin/brew").is_file()
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            false
        }
    }

    pub fn start(&mut self) {
        if self.is_busy() {
            return;
        }
        let msg = if cfg!(target_os = "windows") {
            "Downloading FFmpeg essentials for Windows…".to_owned()
        } else {
            "Installing FFmpeg via Homebrew…".to_owned()
        };
        self.state = FfmpegInstallState::Working(msg);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let spawned = thread::Builder::new().name("ffmpeg-install".into()).spawn(move || {
            let res = install_ffmpeg_blocking();
            let _ = tx.send(res);
        });
        if let Err(e) = spawned {
            self.rx = None;
            self.state = FfmpegInstallState::Failed(format!("Could not start installer: {e}"));
        }
    }

    /// Polls installer progress. Returns `(busy, finished_ok)`.
    pub fn poll(&mut self) -> (bool, bool) {
        if let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    self.rx = None;
                    self.state = FfmpegInstallState::Installed;
                    return (false, true);
                }
                Ok(Err(e)) => {
                    self.rx = None;
                    self.state = FfmpegInstallState::Failed(e);
                    return (false, false);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.rx = None;
                    self.state = FfmpegInstallState::Failed("Installer thread exited unexpectedly.".to_owned());
                    return (false, false);
                }
                Err(mpsc::TryRecvError::Empty) => return (true, false),
            }
        }
        (false, false)
    }
}

fn install_ffmpeg_blocking() -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const URL: &str = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip";

        let dir = managed_ffmpeg_dir().ok_or_else(|| "Could not determine local app data directory.".to_owned())?;
        std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
        let zip_path = dir.join("ffmpeg-essentials.zip.part");
        let _ = std::fs::remove_file(&zip_path);

        let dl_ok = Command::new("curl.exe")
            .args(["-fSL", "--connect-timeout", "15", "--max-time", "600", "-o"])
            .arg(&zip_path)
            .arg(URL)
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .is_ok_and(|s| s.success());
        if !dl_ok {
            let script = format!(
                "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
                 Invoke-WebRequest -UseBasicParsing -Uri '{URL}' -OutFile '{}'",
                zip_path.display().to_string().replace('\'', "''")
            );
            let ps_ok = Command::new("powershell")
                .args(["-NoProfile", "-Command", &script])
                .creation_flags(CREATE_NO_WINDOW)
                .status()
                .is_ok_and(|s| s.success());
            if !ps_ok {
                let _ = std::fs::remove_file(&zip_path);
                return Err("Could not download FFmpeg essentials archive.".to_owned());
            }
        }

        let bytes = std::fs::read(&zip_path).map_err(|e| format!("Could not read downloaded archive: {e}"))?;
        let _ = std::fs::remove_file(&zip_path);
        for bin in ["ffmpeg.exe", "ffprobe.exe"] {
            let payload = crate::updater::extract_binary_from_zip(&bytes, bin)?;
            let dest = dir.join(bin);
            std::fs::write(&dest, payload).map_err(|e| format!("Could not write {}: {e}", dest.display()))?;
        }
        if is_ffmpeg_available() {
            Ok(())
        } else {
            Err("Extracted FFmpeg binaries failed verification.".to_owned())
        }
    }

    #[cfg(target_os = "macos")]
    {
        let brew = if Path::new("/opt/homebrew/bin/brew").is_file() {
            "/opt/homebrew/bin/brew"
        } else {
            "/usr/local/bin/brew"
        };
        let st = Command::new(brew)
            .args(["install", "ffmpeg"])
            .status()
            .map_err(|e| format!("Could not launch brew: {e}"))?;
        if st.success() && is_ffmpeg_available() {
            Ok(())
        } else {
            Err("Homebrew could not install ffmpeg — run `brew install ffmpeg` in Terminal.".to_owned())
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Err("Install `ffmpeg` using your distribution package manager (e.g. `sudo apt install ffmpeg` or `sudo dnf install ffmpeg`).".to_owned())
    }
}

fn tool_command(name: &str) -> Command {
    let program = resolve_tool_path(name);
    #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn probe_bik(path: &Path) -> Option<(u32, u32, f64, usize)> {
    let out = tool_command("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    let mut parts = line.split(',');
    let width = parts.next()?.trim().parse::<u32>().ok()?;
    let height = parts.next()?.trim().parse::<u32>().ok()?;
    let fps = parse_fps(parts.next().unwrap_or("25/1"));
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return None;
    }

    let audio_streams = tool_command("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .count()
        })
        .unwrap_or(0);

    Some((width, height, fps, audio_streams))
}

fn start_video_audio(
    path: &Path,
    audio_track: usize,
    volume: f32,
    stop: Arc<AtomicBool>,
    child_slot: Arc<Mutex<Option<Child>>>,
) -> (Option<cpal::Stream>, Option<JoinHandle<()>>) {
    if std::env::var_os("RH_NO_AUDIO").is_some() || volume <= 0.001 {
        return (None, None);
    }
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else { return (None, None) };
    let Ok(mut cfg) = device.default_output_config() else { return (None, None) };
    let supported_fmt = |f: cpal::SampleFormat| {
        matches!(
            f,
            cpal::SampleFormat::F32
                | cpal::SampleFormat::I16
                | cpal::SampleFormat::U16
                | cpal::SampleFormat::I32
                | cpal::SampleFormat::U32
                | cpal::SampleFormat::F64
        )
    };
    if !supported_fmt(cfg.sample_format()) {
        if let Ok(mut ranges) = device.supported_output_configs() {
            if let Some(best) = ranges.find(|r| supported_fmt(r.sample_format()) && r.channels() >= 1) {
                cfg = best.with_max_sample_rate();
            }
        }
    }
    let sample_rate = cfg.sample_rate();
    let out_channels = cfg.channels().max(1) as usize;

    let map_arg = format!("0:a:{audio_track}");
    let rate_arg = sample_rate.to_string();
    let mut child = match tool_command("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            &map_arg,
            "-vn",
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            &rate_arg,
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            log::warn!("video audio ffmpeg spawn failed: {e}");
            return (None, None);
        }
    };
    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return (None, None);
    };
    if let Ok(mut guard) = child_slot.lock() {
        *guard = Some(child);
    }

    let ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::with_capacity(sample_rate as usize * 4)));
    let max_samples = sample_rate as usize * 2 * 2; // ~2 seconds stereo buffer
    let ring_writer = ring.clone();
    let stop_writer = stop.clone();
    let reader_handle = thread::Builder::new()
        .name("r3-bik-audio".into())
        .spawn(move || {
            let mut raw = vec![0u8; 4096 * 4];
            let mut leftover = Vec::<u8>::new();
            while !stop_writer.load(Ordering::Relaxed) {
                let filled = ring_writer.lock().map(|q| q.len()).unwrap_or(0);
                if filled >= max_samples {
                    thread::sleep(Duration::from_millis(8));
                    continue;
                }
                match stdout.read(&mut raw) {
                    Ok(0) => break,
                    Ok(n) => {
                        leftover.extend_from_slice(&raw[..n]);
                        let usable = leftover.len() & !3;
                        if usable > 0 {
                            if let Ok(mut q) = ring_writer.lock() {
                                for chunk in leftover[..usable].chunks_exact(4) {
                                    q.push_back(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                                }
                            }
                            leftover.drain(..usable);
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .ok();

    let gain = volume.clamp(0.0, 1.0);
    let stream_cfg: cpal::StreamConfig = cfg.clone().into();
    let err_fn = |err| log::warn!("video audio stream error: {err}");
    let ring_cb = ring.clone();
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [f32], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    if out_channels == 1 {
                        frame[0] = (l + r) * 0.5 * gain;
                    } else {
                        frame[0] = l * gain;
                        frame[1] = r * gain;
                        for extra in &mut frame[2..] {
                            *extra = 0.0;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [i16], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    let to_i16 = |x: f32| (x.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                    if out_channels == 1 {
                        frame[0] = to_i16((l + r) * 0.5 * gain);
                    } else {
                        frame[0] = to_i16(l * gain);
                        frame[1] = to_i16(r * gain);
                        for extra in &mut frame[2..] {
                            *extra = 0;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [u16], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    let to_u16 = |x: f32| ((x.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
                    if out_channels == 1 {
                        frame[0] = to_u16((l + r) * 0.5 * gain);
                    } else {
                        frame[0] = to_u16(l * gain);
                        frame[1] = to_u16(r * gain);
                        for extra in &mut frame[2..] {
                            *extra = u16::MAX / 2;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I32 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [i32], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    let to_i32 = |x: f32| (x.clamp(-1.0, 1.0) as f64 * i32::MAX as f64) as i32;
                    if out_channels == 1 {
                        frame[0] = to_i32((l + r) * 0.5 * gain);
                    } else {
                        frame[0] = to_i32(l * gain);
                        frame[1] = to_i32(r * gain);
                        for extra in &mut frame[2..] {
                            *extra = 0;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U32 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [u32], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    let to_u32 = |x: f32| ((x.clamp(-1.0, 1.0) as f64 * 0.5 + 0.5) * u32::MAX as f64) as u32;
                    if out_channels == 1 {
                        frame[0] = to_u32((l + r) * 0.5 * gain);
                    } else {
                        frame[0] = to_u32(l * gain);
                        frame[1] = to_u32(r * gain);
                        for extra in &mut frame[2..] {
                            *extra = u32::MAX / 2;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::F64 => device.build_output_stream(
            stream_cfg,
            move |data: &mut [f64], _| {
                let mut q = ring_cb.lock().ok();
                for frame in data.chunks_exact_mut(out_channels) {
                    let (l, r) = q
                        .as_mut()
                        .and_then(|buf| Some((buf.pop_front()?, buf.pop_front()?)))
                        .unwrap_or((0.0, 0.0));
                    if out_channels == 1 {
                        frame[0] = ((l + r) * 0.5 * gain).clamp(-1.0, 1.0) as f64;
                    } else {
                        frame[0] = (l * gain).clamp(-1.0, 1.0) as f64;
                        frame[1] = (r * gain).clamp(-1.0, 1.0) as f64;
                        for extra in &mut frame[2..] {
                            *extra = 0.0;
                        }
                    }
                }
            },
            err_fn,
            None,
        ),
        _ => return (None, reader_handle),
    };

    let stream = match stream {
        Ok(s) => {
            if let Err(e) = s.play() {
                log::warn!("video audio play failed: {e}");
                None
            } else {
                Some(s)
            }
        }
        Err(e) => {
            log::warn!("video audio build_output_stream failed: {e}");
            None
        }
    };
    (stream, reader_handle)
}

impl VideoPlayer {
    /// Opens and starts streaming a `.bik` video cutscene with language-matched audio.
    pub fn open(data_dir: &Path, filename: &str, language_index: usize, master_volume: f32) -> Option<Self> {
        let path = resolve_bik_path(data_dir, filename)?;
        let (width, height, fps, audio_streams) = match probe_bik(&path) {
            Some(info) => info,
            None => {
                log::warn!("video: ffprobe failed or missing for `{}` (skipping cutscene)", path.display());
                return None;
            }
        };
        let frame_bytes = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
        let mut child = match tool_command("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-map", "0:v:0", "-an", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                log::warn!("video: ffmpeg spawn failed for `{}`: {e}", path.display());
                return None;
            }
        };
        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        };

        let stop = Arc::new(AtomicBool::new(false));
        let video_child = Arc::new(Mutex::new(Some(child)));
        let audio_child = Arc::new(Mutex::new(None));
        let (frame_tx, frame_rx) = mpsc::sync_channel::<Vec<u8>>(6);

        let stop_v = stop.clone();
        let video_thread = thread::Builder::new()
            .name("r3-bik-video".into())
            .spawn(move || {
                while !stop_v.load(Ordering::Relaxed) {
                    let mut buf = vec![0u8; frame_bytes];
                    let mut got = 0usize;
                    while got < frame_bytes {
                        match stdout.read(&mut buf[got..]) {
                            Ok(0) => return,
                            Ok(n) => got += n,
                            Err(_) => return,
                        }
                    }
                    if frame_tx.send(buf).is_err() {
                        return;
                    }
                }
            })
            .ok();

        let (audio_stream, audio_thread) = if audio_streams > 0 {
            let track = if language_index < audio_streams { language_index } else { 0 };
            start_video_audio(&path, track, master_volume, stop.clone(), audio_child.clone())
        } else {
            (None, None)
        };

        log::info!(
            "video: playing `{}` ({width}x{height} @ {fps:.2} fps, audio track {}/{})",
            path.display(),
            if audio_streams > 0 { language_index.min(audio_streams - 1) } else { 0 },
            audio_streams
        );

        Some(Self {
            filename: filename.to_string(),
            width,
            height,
            fps,
            frame_rx,
            texture: None,
            started: None,
            frames_shown: 0,
            finished: false,
            stop,
            video_child,
            audio_child,
            _video_thread: video_thread,
            _audio_thread: audio_thread,
            _audio_stream: audio_stream,
        })
    }

    /// Advances the video clock and returns the current frame texture (or `None`
    /// once the cutscene reaches EOF).
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<&TextureHandle> {
        if self.finished {
            return None;
        }
        let target_frame = match self.started {
            Some(t0) => (t0.elapsed().as_secs_f64() * self.fps) as u64,
            None => 0,
        };
        let mut latest: Option<Vec<u8>> = None;
        while self.frames_shown <= target_frame {
            let recv = if self.started.is_none() {
                self.frame_rx.recv_timeout(Duration::from_millis(250)).map_err(|e| match e {
                    mpsc::RecvTimeoutError::Timeout => mpsc::TryRecvError::Empty,
                    mpsc::RecvTimeoutError::Disconnected => mpsc::TryRecvError::Disconnected,
                })
            } else {
                self.frame_rx.try_recv()
            };
            match recv {
                Ok(rgba) => {
                    if self.started.is_none() {
                        self.started = Some(Instant::now());
                    }
                    self.frames_shown += 1;
                    latest = Some(rgba);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.finished = true;
                    break;
                }
            }
        }

        if let Some(rgba) = latest {
            let image = ColorImage::from_rgba_unmultiplied([self.width as usize, self.height as usize], &rgba);
            match &mut self.texture {
                Some(tex) => tex.set(image, TextureOptions::LINEAR),
                None => self.texture = Some(ctx.load_texture("bik_video_frame", image, TextureOptions::LINEAR)),
            }
        }

        if self.finished {
            None
        } else {
            self.texture.as_ref()
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self._audio_stream = None;
        for slot in [&self.video_child, &self.audio_child] {
            if let Ok(mut g) = slot.lock() {
                if let Some(mut c) = g.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_and_probe_doctor_otto_bik() {
        let Some(data_dir) = r3_data::install::guess().and_then(|d| r3_data::install::data_dir(&d)) else { return };
        let path = resolve_bik_path(&data_dir, "menu10.bik").expect("videos/menu10.bik must resolve");
        let (w, h, fps, audio) = probe_bik(&path).expect("ffprobe must decode menu10.bik");
        assert_eq!((w, h), (320, 400));
        assert!((fps - 25.0).abs() < 0.5);
        assert_eq!(audio, 5, "menu10.bik should carry all 5 voice language tracks");
        // Verify case-insensitive resolution (e.g. `harry.bik` -> `Harry.bik`).
        assert!(resolve_bik_path(&data_dir, "harry.bik").is_some());
    }
}
