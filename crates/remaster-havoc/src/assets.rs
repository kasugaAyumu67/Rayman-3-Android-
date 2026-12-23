//! The engine's replaceable assets: reworked textures, fonts and text
//! textures, kept up to date while it runs. Every texture lookup goes through
//! [`Assets::texture`], so all parts of the engine see the same replacements.
//!
//! A texture comes from, in this order: a reworked PNG in the rework folder, a
//! text texture entry (generated from a font), or the game's original.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use r3_data::cnt::CntArchive;
use r3_data::gf::{self, GfFormat, Image};

use crate::fonts::FontSet;
use crate::rework::Rework;
use crate::text::TextDefs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSource {
    Original,
    Reworked,
    /// Generated from a text texture entry.
    Text,
}

/// Facts about a texture as the game ships it.
#[derive(Debug, Clone, Copy)]
pub struct OriginalInfo {
    pub format: GfFormat,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
}

pub struct ResolvedTexture {
    pub source: TextureSource,
    /// Mip levels, full size first. Replacements come as one level; the
    /// renderer makes its own.
    pub mips: Vec<Image>,
    pub original: OriginalInfo,
}

/// One consistent state of the replaceable assets.
pub struct Assets {
    pub rework: Rework,
    pub fonts: FontSet,
    pub texts: TextDefs,
    /// Files in the rework folder with their modification times.
    files: HashMap<PathBuf, SystemTime>,
    /// Bumped when the fonts or the text entries change.
    pub fonts_version: u64,
    pub texts_version: u64,
    pub version: u64,
}

/// What differs between two states.
#[derive(Debug, Default)]
pub struct Changes {
    pub fonts: bool,
    pub texts: bool,
    /// Rework files added, changed or removed.
    pub files: HashSet<PathBuf>,
}

impl Assets {
    fn load(rework: Rework) -> Self {
        let files = rework.scan();
        let fonts = FontSet::load(&rework.fonts_dir());
        let texts = TextDefs::load(&rework.text_file());
        Self { rework, fonts, texts, files, fonts_version: 0, texts_version: 0, version: 0 }
    }

    /// Where a texture comes from now.
    pub fn source(&self, archive_name: &str, entry_path: &str) -> TextureSource {
        if self.files.contains_key(&self.rework.path_for(archive_name, entry_path)) {
            TextureSource::Reworked
        } else if self.texts.get(entry_path).is_some() {
            TextureSource::Text
        } else {
            TextureSource::Original
        }
    }

    /// A texture as the engine uses it, or with `original` as the game ships it.
    pub fn texture(&self, archive_name: &str, archive: &CntArchive, index: usize, original: bool) -> Result<ResolvedTexture, String> {
        let entry = &archive.entries()[index];
        let raw = archive.read(entry).map_err(|e| e.to_string())?;
        let decoded = || gf::decode(&raw).map_err(|e| e.to_string());
        let info = |tex: &gf::GfTexture| OriginalInfo {
            format: tex.format,
            width: tex.width(),
            height: tex.height(),
            levels: tex.mips.len() as u32,
        };
        if !original {
            if let Some(image) = self.rework.load(archive_name, &entry.path) {
                let image = image?;
                let (format, width, height, levels) = gf::peek(&raw).map_err(|e| e.to_string())?;
                let original = OriginalInfo { format, width, height, levels };
                return Ok(ResolvedTexture { source: TextureSource::Reworked, mips: vec![image], original });
            }
            if let Some(def) = self.texts.get(&entry.path) {
                let tex = decoded()?;
                let image = crate::text::render(def, &self.fonts, &tex.mips[0]);
                return Ok(ResolvedTexture { source: TextureSource::Text, mips: vec![image], original: info(&tex) });
            }
        }
        let tex = decoded()?;
        let original = info(&tex);
        Ok(ResolvedTexture { source: TextureSource::Original, mips: tex.mips, original })
    }

    /// What changed since `older`.
    pub fn changes_since(&self, older: &Assets) -> Changes {
        let files = self
            .files
            .iter()
            .filter(|(p, t)| older.files.get(*p) != Some(*t))
            .map(|(p, _)| p.clone())
            .chain(older.files.keys().filter(|p| !self.files.contains_key(*p)).cloned())
            .collect();
        Changes { fonts: self.fonts_version != older.fonts_version, texts: self.texts_version != older.texts_version, files }
    }
}

/// Holds the current [`Assets`] and replaces them when files change.
pub struct AssetHub {
    current: Arc<Assets>,
    next_check: Instant,
}

impl AssetHub {
    pub fn new(rework: Rework) -> Self {
        Self { current: Arc::new(Assets::load(rework)), next_check: Instant::now() + Duration::from_secs(1) }
    }

    pub fn current(&self) -> Arc<Assets> {
        self.current.clone()
    }

    /// Looks for changed files (at most once a second); returns whether the
    /// assets changed.
    pub fn refresh(&mut self) -> bool {
        if Instant::now() < self.next_check {
            return false;
        }
        self.next_check = Instant::now() + Duration::from_secs(1);
        let old = &self.current;
        let files = old.rework.scan();
        if files == old.files {
            return false;
        }
        let changed = |p: &PathBuf| old.files.get(p) != files.get(p);
        let all: HashSet<&PathBuf> = files.keys().chain(old.files.keys()).collect();
        let fonts_dir = old.rework.fonts_dir();
        let text_file = old.rework.text_file();
        let fonts_changed = all.iter().any(|p| p.starts_with(&fonts_dir) && changed(p));
        let texts_changed = changed(&text_file);
        let next = Assets {
            rework: old.rework.clone(),
            fonts: if fonts_changed { FontSet::load(&fonts_dir) } else { old.fonts.clone() },
            texts: if texts_changed { TextDefs::load(&text_file) } else { old.texts.clone() },
            files,
            fonts_version: old.fonts_version + fonts_changed as u64,
            texts_version: old.texts_version + texts_changed as u64,
            version: old.version + 1,
        };
        self.current = Arc::new(next);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes every built-in text texture next to its original as PNG, for
    /// checking how they look: `R3_PREVIEW=<dir> cargo test -- --ignored previews`.
    #[test]
    #[ignore]
    fn previews() {
        let out = PathBuf::from(std::env::var_os("R3_PREVIEW").expect("set R3_PREVIEW to an output folder"));
        let dir = std::env::var_os("R3_DATA").map(PathBuf::from).or_else(r3_data::install::guess).expect("game");
        let data = r3_data::install::data_dir(&dir).expect("game data");
        let archive = CntArchive::open(data.join("tex32_1.cnt")).unwrap();
        let assets = Assets::load(Rework::new(out.join("no-rework")));
        std::fs::create_dir_all(&out).unwrap();
        for path in assets.texts.paths() {
            let i = archive.entries().iter().position(|e| e.path.eq_ignore_ascii_case(&path)).expect(&path);
            let name = path.replace('/', "_");
            for (original, suffix) in [(true, "original"), (false, "text")] {
                let tex = assets.texture("tex32_1.cnt", &archive, i, original).unwrap();
                crate::rework::write_png(&out.join(format!("{name}.{suffix}.png")), &tex.mips[0]).unwrap();
            }
        }
    }
}
