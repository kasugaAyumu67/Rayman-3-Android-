//! Embeds the Remaster Havoc Windows `.exe` icon resource when building on
//! Windows hosts with MSVC `rc.exe` or GNU `windres`. Skips cleanly during
//! cross-checks or on non-Windows targets.

fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=assets/icon.rc");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let rc_path = std::path::Path::new("assets/icon.rc");
    if !rc_path.is_file() || !std::path::Path::new("assets/icon.ico").is_file() {
        return;
    }

    // Only invoke native resource compilers when available on the build host.
    #[cfg(target_os = "windows")]
    {
        let res_path = out_dir.join("icon.res");
        let ok = try_rc_exe(rc_path, &res_path) || try_windres(rc_path, &res_path);
        if ok && res_path.is_file() {
            println!("cargo:rustc-link-arg-bins={}", res_path.display());
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = out_dir;
    }
}

#[cfg(target_os = "windows")]
fn try_rc_exe(rc_path: &std::path::Path, res_path: &std::path::Path) -> bool {
    let mut candidates = vec![std::path::PathBuf::from("rc.exe")];
    if let Ok(pf86) = std::env::var("ProgramFiles(x86)") {
        let kits = std::path::Path::new(&pf86).join("Windows Kits").join("10").join("bin");
        if let Ok(entries) = std::fs::read_dir(&kits) {
            let mut dirs: Vec<_> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            for d in dirs.into_iter().rev() {
                let p = d.join("x64").join("rc.exe");
                if p.is_file() {
                    candidates.push(p);
                }
            }
        }
    }
    for bin in candidates {
        if let Ok(st) = std::process::Command::new(&bin)
            .args(["/nologo", "/fo"])
            .arg(res_path)
            .arg(rc_path)
            .status()
        {
            if st.success() {
                return true;
            }
        }
    }
    false
}

#[cfg(target_os = "windows")]
fn try_windres(rc_path: &std::path::Path, res_path: &std::path::Path) -> bool {
    std::process::Command::new("windres")
        .arg(rc_path)
        .args(["-O", "coff", "-o"])
        .arg(res_path)
        .status()
        .is_ok_and(|s| s.success())
}
