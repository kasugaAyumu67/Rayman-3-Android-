//! Locating and validating an existing Rayman 3: Hoodlum Havoc installation.
//!
//! Remaster Havoc ships with no original game assets and strictly requires a
//! pre-installed copy of Rayman 3 (`Gamedatabin` holding `fix.lvl` and the
//! texture archives).

use std::fmt;
use std::path::{Path, PathBuf};

/// Core archives required inside `Gamedatabin` for a valid Rayman 3 PC install.
pub const REQUIRED_DATA_FILES: [&str; 4] = ["fix.lvl", "tex32_1.cnt", "tex32_2.cnt", "vignette.cnt"];

/// Result of validating a candidate Rayman 3 installation directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallError {
    /// Directory does not exist or does not contain `fix.lvl` / `Gamedatabin`.
    NotFound(PathBuf),
    /// `Gamedatabin` was found, but one or more required game archives are missing.
    Incomplete { data_dir: PathBuf, missing: Vec<&'static str> },
}

impl fmt::Display for InstallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(p) => write!(
                f,
                "No Rayman 3 installation found in {}. Select your Rayman 3 game folder (containing Gamedatabin) or install the game first.",
                p.display()
            ),
            Self::Incomplete { data_dir, missing } => write!(
                f,
                "Incomplete Rayman 3 installation in {} (missing {}). Verify or reinstall Rayman 3.",
                data_dir.display(),
                missing.join(", ")
            ),
        }
    }
}

impl std::error::Error for InstallError {}

/// Finds a file inside `dir` matching `name` case-insensitively.
pub fn find_file_ci(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    entries
        .flatten()
        .map(|e| e.path())
        .find(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case(name)))
}

/// The `Gamedatabin` folder inside a game folder, or the folder itself if it
/// already contains `fix.lvl` (case-insensitive).
pub fn data_dir(game_or_data: &Path) -> Option<PathBuf> {
    if find_file_ci(game_or_data, "fix.lvl").is_some() {
        return Some(game_or_data.to_path_buf());
    }
    // The folder's capitalization varies across retail, GOG, and Ubisoft releases.
    let entries = std::fs::read_dir(game_or_data).ok()?;
    entries
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("gamedatabin"))
                && find_file_ci(p, "fix.lvl").is_some()
        })
}

/// Validates that `game_or_data` points to a complete pre-installed copy of
/// Rayman 3 containing all required core files (`fix.lvl`, `tex32_1.cnt`,
/// `tex32_2.cnt`, `vignette.cnt`), returning the resolved `Gamedatabin` path.
pub fn validate_install(game_or_data: &Path) -> Result<PathBuf, InstallError> {
    let Some(dir) = data_dir(game_or_data) else {
        return Err(InstallError::NotFound(game_or_data.to_path_buf()));
    };
    let missing: Vec<&'static str> = REQUIRED_DATA_FILES
        .iter()
        .copied()
        .filter(|name| find_file_ci(&dir, name).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(InstallError::Incomplete { data_dir: dir, missing });
    }
    Ok(dir)
}

/// Checks whether a complete Rayman 3 installation lives alongside the running
/// executable (the primary layout when installed directly over Rayman 3).
pub fn adjacent_to_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut dir = exe.parent();
    // Check up to 4 levels up so layouts like `Rayman 3/`, `Rayman 3/RemasterHavoc/`,
    // and macOS `Rayman 3/Remaster Havoc.app/Contents/MacOS/remaster-havoc` all auto-detect.
    for _ in 0..4 {
        let Some(candidate) = dir else { break };
        if let Ok(valid) = validate_install(candidate) {
            return Some(valid);
        }
        dir = candidate.parent();
    }
    None
}

/// Detects an existing Rayman 3 installation in priority order:
/// 1. `R3_DATA` environment variable (if set)
/// 2. Adjacent to the executable (installed directly over Rayman 3)
/// 3. Current working directory
/// 4. Standard OS / storefront install paths (GOG, Ubisoft Connect, Steam, Retail, Lutris/Heroic/Wine)
pub fn guess() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("R3_DATA") {
        if !env_dir.is_empty() {
            if let Ok(valid) = validate_install(Path::new(&env_dir)) {
                return Some(valid);
            }
        }
    }

    if let Some(local) = adjacent_to_exe() {
        return Some(local);
    }

    if let Ok(cwd) = std::env::current_dir() {
        if let Ok(valid) = validate_install(&cwd) {
            return Some(valid);
        }
    }

    for candidate in platform_candidates() {
        if let Ok(valid) = validate_install(&candidate) {
            return Some(valid);
        }
    }

    None
}

#[cfg(target_os = "windows")]
fn platform_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let rel_paths = [
        r"GOG Games\Rayman 3",
        r"GOG Galaxy\Games\Rayman 3",
        r"Ubisoft\Ubisoft Game Launcher\games\Rayman 3",
        r"Ubisoft\Rayman 3",
        r"Ubi Soft\Rayman3",
        r"Steam\steamapps\common\Rayman 3",
        r"SteamLibrary\steamapps\common\Rayman 3",
        r"Games\Rayman 3",
        r"Rayman 3",
    ];

    for env_key in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
        if let Some(base) = std::env::var_os(env_key) {
            let base = PathBuf::from(base);
            for rel in &rel_paths {
                out.push(base.join(rel));
            }
        }
    }

    // Check root folders across mounted drive letters (C: through Z:).
    for letter in b'C'..=b'Z' {
        let drive = PathBuf::from(format!("{}:\\", letter as char));
        if drive.exists() {
            for rel in &rel_paths {
                out.push(drive.join(rel));
            }
        }
    }
    out
}

#[cfg(target_os = "macos")]
fn platform_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    out.push(PathBuf::from("/Applications/Rayman 3"));

    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return out;
    };
    let direct = [
        "GOG Games/Rayman 3",
        "Games/Rayman 3",
        "Games/Heroic/Rayman 3",
        "Games/Heroic/Prefixes/default/Rayman 3/drive_c/GOG Games/Rayman 3",
        "Applications/Rayman 3",
        ".wine/drive_c/GOG Games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/GOG Galaxy/Games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/Ubi Soft/Rayman3",
    ];
    for rel in direct {
        out.push(home.join(rel));
    }

    // Scan CrossOver and Whisky bottles dynamically.
    let bottle_roots = [
        home.join("Library/Application Support/CrossOver/Bottles"),
        home.join("Library/Containers/com.isaacmarovitz.Whisky/Bottles"),
    ];
    let wine_subpaths = [
        "drive_c/GOG Games/Rayman 3",
        "drive_c/Program Files (x86)/GOG Galaxy/Games/Rayman 3",
        "drive_c/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Rayman 3",
        "drive_c/Program Files (x86)/Ubi Soft/Rayman3",
    ];
    for root in bottle_roots {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let bottle = entry.path();
                if bottle.is_dir() {
                    for sub in wine_subpaths {
                        out.push(bottle.join(sub));
                    }
                }
            }
        }
    }
    out
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn platform_candidates() -> Vec<PathBuf> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let rel_paths = [
        "Games/gog/rayman-3-hoodlum-havoc/drive_c/GOG Games/Rayman 3",
        "Games/rayman-3-hoodlum-havoc/drive_c/GOG Games/Rayman 3",
        "Games/Heroic/Rayman 3",
        "Games/Heroic/Prefixes/default/Rayman 3/drive_c/GOG Games/Rayman 3",
        ".var/app/com.heroicgameslauncher.hgl/config/heroic/Prefixes/default/Rayman 3/drive_c/GOG Games/Rayman 3",
        ".wine/drive_c/GOG Games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/GOG Galaxy/Games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Rayman 3",
        ".wine/drive_c/Program Files (x86)/Ubi Soft/Rayman3",
        ".local/share/Steam/steamapps/common/Rayman 3",
        ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Rayman 3",
        "GOG Games/Rayman 3",
    ];
    let mut out: Vec<PathBuf> = rel_paths.into_iter().map(|r| home.join(r)).collect();

    // Also scan native & Flatpak Bottles prefixes.
    let bottles_roots = [
        home.join(".local/share/bottles/bottles"),
        home.join(".var/app/com.usebottles.bottles/data/bottles/bottles"),
    ];
    let wine_subpaths = [
        "drive_c/GOG Games/Rayman 3",
        "drive_c/Program Files (x86)/GOG Galaxy/Games/Rayman 3",
        "drive_c/Program Files (x86)/Ubisoft/Ubisoft Game Launcher/games/Rayman 3",
        "drive_c/Program Files (x86)/Ubi Soft/Rayman3",
    ];
    for root in bottles_roots {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let bottle = entry.path();
                if bottle.is_dir() {
                    for sub in wine_subpaths {
                        out.push(bottle.join(sub));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rh-install-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn validate_install_requires_all_core_files_and_handles_mixed_case() {
        let root = temp_dir("validate");
        assert!(matches!(validate_install(&root), Err(InstallError::NotFound(_))));

        let data = root.join("GameDataBin");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("Fix.LVL"), b"stub").unwrap();
        match validate_install(&root) {
            Err(InstallError::Incomplete { missing, .. }) => {
                assert_eq!(missing, vec!["tex32_1.cnt", "tex32_2.cnt", "vignette.cnt"]);
            }
            other => panic!("expected Incomplete, got {other:?}"),
        }

        std::fs::write(data.join("Tex32_1.cnt"), b"stub").unwrap();
        std::fs::write(data.join("tex32_2.cnt"), b"stub").unwrap();
        std::fs::write(data.join("VIGNETTE.CNT"), b"stub").unwrap();

        assert_eq!(validate_install(&root), Ok(data.clone()));
        assert_eq!(validate_install(&data), Ok(data));

        let _ = std::fs::remove_dir_all(&root);
    }
}
