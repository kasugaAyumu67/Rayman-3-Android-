//! Reworked textures: editable PNG versions of the game's textures that the
//! engine loads in place of the originals.
//!
//! The rework folder mirrors the archives:
//!
//! ```text
//! textures/<path in tex32_1.cnt or tex32_2.cnt>.png   e.g. textures/menu/mnu_opti.png
//! vignettes/<path in vignette.cnt>.png                 e.g. vignettes/loadingb_01.png
//! fonts/<role>.ttf or .otf                             see crate::fonts
//! text.toml                                            see crate::text
//! ```
//!
//! The two tex32 archives share one namespace, as they do in the game, so one
//! PNG replaces the texture wherever it is used. A reworked texture can have any
//! size; keep the aspect ratio so it maps onto the game's surfaces the same way.
//! Changed files are picked up while the engine runs.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use r3_data::cnt::CntArchive;
use r3_data::gf::{self, Image};

/// Outcome of exporting several textures.
#[derive(Debug, Default)]
pub struct ExportReport {
    pub written: usize,
    /// Already in the rework folder, so left alone.
    pub kept: usize,
    pub failed: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Rework {
    root: PathBuf,
}

impl Rework {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Default rework folder: prefers a bundled `rework/` directory next to the
    /// executable (when installed over Rayman 3), falling back to the per-user
    /// data directory (`~/.local/share/remaster-havoc/rework` on Linux,
    /// `%APPDATA%\remaster-havoc\rework` on Windows).
    pub fn default_root() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let local = parent.join("rework");
                if local.is_dir() {
                    return local;
                }
            }
        }
        dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("remaster-havoc").join("rework")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Font files that replace the built-in fonts (see `crate::fonts`).
    pub fn fonts_dir(&self) -> PathBuf {
        self.root.join("fonts")
    }

    /// Text texture entries (see `crate::text`).
    pub fn text_file(&self) -> PathBuf {
        self.root.join("text.toml")
    }

    /// How windy each level is (see `crate::climate`).
    pub fn wind_file(&self) -> PathBuf {
        self.root.join("wind.toml")
    }

    /// Modern material entries (see `crate::modern`).
    pub fn materials_file(&self) -> PathBuf {
        self.root.join("materials.toml")
    }

    /// Reworked `.obj` mesh overrides (see `crate::rework_mesh`).
    pub fn meshes_dir(&self) -> PathBuf {
        self.root.join("meshes")
    }

    /// Where the reworked version of a texture lives (whether or not it exists).
    pub fn path_for(&self, archive: &str, entry_path: &str) -> PathBuf {
        let family = if archive.starts_with("vignette") { "vignettes" } else { "textures" };
        self.root.join(family).join(Path::new(entry_path).with_extension("png"))
    }

    /// The reworked texture, if there is one (using a fast mtime-validated raw
    /// binary cache in `rework/.cache/textures/` so 4× HD upscaled PNGs reload
    /// almost instantaneously).
    pub fn load(&self, archive: &str, entry_path: &str) -> Option<Result<Image, String>> {
        let path = self.path_for(archive, entry_path);
        path.is_file().then(|| load_png_cached(&self.root, &path).map_err(|e| format!("{}: {e}", path.display())))
    }

    /// Writes `image` as the starting point for reworking a texture. An existing
    /// file is kept (it may hold someone's work); returns whether one was written.
    pub fn export(&self, archive: &str, entry_path: &str, image: &Image) -> Result<bool, String> {
        let path = self.path_for(archive, entry_path);
        if path.exists() {
            return Ok(false);
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        // write next to it and rename, so a half-written file is never loaded
        let tmp = path.with_extension("png.part");
        write_png(&tmp, image).and_then(|_| std::fs::rename(&tmp, &path).map_err(|e| e.to_string())).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(true)
    }

    /// Exports the originals of some textures of an archive as starting points
    /// for reworking them (see [`Rework::export`]).
    pub fn export_originals(
        &self,
        archive_name: &str,
        archive: &CntArchive,
        entries: impl IntoIterator<Item = usize>,
        report: &mut ExportReport,
    ) {
        for i in entries {
            let entry = &archive.entries()[i];
            let result = archive
                .read(entry)
                .map_err(|e| e.to_string())
                .and_then(|raw| gf::decode(&raw).map_err(|e| e.to_string()))
                .and_then(|tex| self.export(archive_name, &entry.path, &tex.mips[0]));
            match result {
                Ok(true) => report.written += 1,
                Ok(false) => report.kept += 1,
                Err(e) => report.failed.push(format!("{}: {e}", entry.path)),
            }
        }
    }

    /// Modification times of the files in the rework folder (leaving out
    /// exports still being written).
    pub fn scan(&self) -> HashMap<PathBuf, SystemTime> {
        let mut found = HashMap::new();
        let mut stack = vec![self.root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let Ok(meta) = entry.metadata() else { continue };
                let path = entry.path();
                if meta.is_dir() {
                    stack.push(path);
                } else if !path.extension().is_some_and(|e| e == "part") {
                    found.insert(path, meta.modified().unwrap_or(SystemTime::UNIX_EPOCH));
                }
            }
        }
        found
    }
}

/// Reads a PNG of any colour type and bit depth as RGBA8.
pub fn cache_key_for(path: &Path) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in path.to_string_lossy().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Loads a reworked PNG via a tiny raw RGBA binary cache (`rework/.cache/textures/`)
/// invalidated automatically by file size & mtime — eliminates repeated PNG decompression
/// stalls when using 4× HD upscaled texture packs.
fn load_png_cached(rework_root: &Path, path: &Path) -> Result<Image, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let src_len = meta.len();
    let src_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());

    // Only cache larger textures (>= 64 KB PNG, e.g. 512px–2048px HD reworks)
    let cache_path = (src_len >= 65_536).then(|| {
        rework_root
            .join(".cache")
            .join("textures")
            .join(format!("{:016x}.r3tex", cache_key_for(path)))
    });

    if let Some(cp) = &cache_path {
        if let Ok(bytes) = std::fs::read(cp) {
            if bytes.len() >= 28 && &bytes[0..4] == b"R3TX" {
                let len = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
                let mtime = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
                let width = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
                let height = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
                let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
                if len == src_len && mtime == src_mtime && bytes.len() == 28 + expected {
                    return Ok(Image { width, height, rgba: bytes[28..].to_vec() });
                }
            }
        }
    }

    let img = read_png(path)?;
    if let Some(cp) = &cache_path {
        if let Some(parent) = cp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut buf = Vec::with_capacity(28 + img.rgba.len());
        buf.extend_from_slice(b"R3TX");
        buf.extend_from_slice(&src_len.to_le_bytes());
        buf.extend_from_slice(&src_mtime.to_le_bytes());
        buf.extend_from_slice(&img.width.to_le_bytes());
        buf.extend_from_slice(&img.height.to_le_bytes());
        buf.extend_from_slice(&img.rgba);
        let tmp = cp.with_extension("r3tex.part");
        if std::fs::write(&tmp, &buf).is_ok() {
            let _ = std::fs::rename(&tmp, cp);
        }
    }
    Ok(img)
}

fn read_png(path: &Path) -> Result<Image, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("image too large")?];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let data = &buf[..info.buffer_size()];
    let (w, h) = (info.width as usize, info.height as usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    let rows = data.chunks_exact(info.line_size);
    match info.color_type {
        png::ColorType::Rgba => rows.for_each(|r| rgba.extend_from_slice(&r[..w * 4])),
        png::ColorType::Rgb => {
            rows.for_each(|r| r[..w * 3].chunks_exact(3).for_each(|p| rgba.extend_from_slice(&[p[0], p[1], p[2], 255])))
        }
        png::ColorType::GrayscaleAlpha => {
            rows.for_each(|r| r[..w * 2].chunks_exact(2).for_each(|p| rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])))
        }
        png::ColorType::Grayscale => rows.for_each(|r| r[..w].iter().for_each(|&v| rgba.extend_from_slice(&[v, v, v, 255]))),
        png::ColorType::Indexed => return Err("palette image was not expanded".into()),
    }
    Ok(Image { width: info.width, height: info.height, rgba })
}

/// Writes RGBA8 as PNG; images without transparency are written as RGB.
pub fn write_png(path: &Path, image: &Image) -> Result<(), String> {
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width, image.height);
    let opaque = image.rgba.chunks_exact(4).all(|p| p[3] == 255);
    encoder.set_color(if opaque { png::ColorType::Rgb } else { png::ColorType::Rgba });
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    if opaque {
        let rgb: Vec<u8> = image.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        writer.write_image_data(&rgb)
    } else {
        writer.write_image_data(&image.rgba)
    }
    .and_then(|_| writer.finish())
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rh-rework-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn paths_mirror_the_archives() {
        let r = Rework::new(PathBuf::from("/r"));
        assert_eq!(r.path_for("tex32_1.cnt", "menu/mnu_opti.gf"), PathBuf::from("/r/textures/menu/mnu_opti.png"));
        assert_eq!(r.path_for("tex32_2.cnt", "menu/mnu_opti.gf"), PathBuf::from("/r/textures/menu/mnu_opti.png"));
        assert_eq!(r.path_for("vignette.cnt", "loadingb_01.gf"), PathBuf::from("/r/vignettes/loadingb_01.png"));
    }

    #[test]
    fn export_round_trips_and_keeps_existing_work() {
        let root = temp_root("export");
        let r = Rework::new(root.clone());
        let image = Image { width: 2, height: 1, rgba: vec![255, 0, 0, 255, 0, 0, 255, 128] };
        assert_eq!(r.export("tex32_1.cnt", "menu/a.gf", &image), Ok(true));
        let back = r.load("tex32_1.cnt", "menu/a.gf").unwrap().unwrap();
        assert_eq!((back.width, back.height, back.rgba.clone()), (2, 1, image.rgba.clone()));
        let other = Image { width: 1, height: 1, rgba: vec![0, 0, 0, 255] };
        assert_eq!(r.export("tex32_1.cnt", "menu/a.gf", &other), Ok(false));
        assert_eq!(r.load("tex32_1.cnt", "menu/a.gf").unwrap().unwrap().width, 2);
        assert_eq!(r.scan().len(), 1);
        let _ = std::fs::remove_dir_all(root);
    }

    /// Exports the menu textures of the installed game (skipped without one;
    /// `R3_DATA` overrides where to look).
    #[test]
    fn exports_the_installed_menu_textures() {
        let Some(dir) = std::env::var_os("R3_DATA").map(PathBuf::from).or_else(r3_data::install::guess) else { return };
        let Some(data) = r3_data::install::data_dir(&dir) else { return };
        let archive = CntArchive::open(data.join("tex32_1.cnt")).unwrap();
        let menu: Vec<usize> = (0..archive.entries().len()).filter(|&i| archive.entries()[i].dir() == "menu").collect();
        assert!(!menu.is_empty());
        let root = temp_root("installed");
        let r = Rework::new(root.clone());
        let mut report = ExportReport::default();
        r.export_originals("tex32_1.cnt", &archive, menu.iter().copied(), &mut report);
        assert_eq!((report.written, report.kept, report.failed.len()), (menu.len(), 0, 0));
        // the PNG holds exactly the decoded original
        for &i in &menu {
            let entry = &archive.entries()[i];
            let original = gf::decode(&archive.read(entry).unwrap()).unwrap();
            let png = r.load("tex32_1.cnt", &entry.path).unwrap().unwrap();
            assert_eq!((png.width, png.height), (original.width(), original.height()));
            assert!(png.rgba == original.mips[0].rgba, "{} differs", entry.path);
        }
        // a second export keeps the files
        let mut again = ExportReport::default();
        r.export_originals("tex32_1.cnt", &archive, menu.iter().copied(), &mut again);
        assert_eq!((again.written, again.kept), (0, menu.len()));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn opaque_images_are_written_as_rgb() {
        let root = temp_root("rgb");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("a.png");
        write_png(&path, &Image { width: 1, height: 1, rgba: vec![1, 2, 3, 255] }).unwrap();
        let decoder = png::Decoder::new(BufReader::new(File::open(&path).unwrap()));
        assert_eq!(decoder.read_info().unwrap().info().color_type, png::ColorType::Rgb);
        assert_eq!(read_png(&path).unwrap().rgba, vec![1, 2, 3, 255]);
        let _ = std::fs::remove_dir_all(root);
    }
}
