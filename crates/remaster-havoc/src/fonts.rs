//! Fonts. All text, in the menus and in the game, is drawn from font files
//! (TrueType or OpenType) by role. Each role has a built-in font; a file named
//! after the role in the rework folder's `fonts/` replaces it:
//!
//! ```text
//! rework/fonts/game_text.ttf     (or .otf)
//! ```
//!
//! The game's own bitmap font sheets (`texts/typoray3.gf`, `polices.gf`) are
//! not used: their text is drawn with the `game_text` and `small_text` fonts.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ab_glyph::FontArc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    MenuTitle,
    MenuText,
    MenuTextBold,
    GameText,
    SmallText,
    Titles,
}

impl Role {
    /// Game text first: that is what most font changes are about.
    pub const ALL: [Role; 6] = [Role::GameText, Role::Titles, Role::SmallText, Role::MenuTitle, Role::MenuText, Role::MenuTextBold];

    /// The file name (without extension) that replaces this role's font.
    pub fn key(self) -> &'static str {
        match self {
            Role::MenuTitle => "menu_title",
            Role::MenuText => "menu_text",
            Role::MenuTextBold => "menu_text_bold",
            Role::GameText => "game_text",
            Role::SmallText => "small_text",
            Role::Titles => "titles",
        }
    }

    pub fn from_key(key: &str) -> Option<Role> {
        Role::ALL.into_iter().find(|r| r.key() == key)
    }

    pub fn label(self) -> &'static str {
        match self {
            Role::MenuTitle => "Menu titles",
            Role::MenuText => "Menu text",
            Role::MenuTextBold => "Menu text, bold",
            Role::GameText => "Game text",
            Role::SmallText => "Small text",
            Role::Titles => "Title images",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Role::MenuTitle => "Headings and entries of the menus.",
            Role::MenuText => "Body text of the menus.",
            Role::MenuTextBold => "Buttons and labels in the menus.",
            Role::GameText => "Dialogue, messages and the HUD. Replaces the game's font sheet texts/typoray3.",
            Role::SmallText => "Small print. Replaces the game's font sheet polices.",
            Role::Titles => "Text that the game draws as images: \"Stage clear\", the mini-game names.",
        }
    }

    /// Sample text for previews.
    pub fn sample(self) -> &'static str {
        match self {
            Role::MenuTitle => "Options",
            Role::MenuText | Role::MenuTextBold => "Fullscreen, vertical sync, menu size",
            Role::GameText => "The quick brown fox jumps over the lazy dog. 0123456789 ÀÉÎÕÜ ß!?",
            Role::SmallText => "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz 0123456789",
            Role::Titles => "STAGE CLEAR",
        }
    }

    fn builtin(self) -> (&'static str, &'static [u8]) {
        const LILITA: &[u8] = include_bytes!("../assets/fonts/LilitaOne-Regular.ttf");
        const INTER: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
        const INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");
        match self {
            Role::MenuTitle | Role::Titles => ("Lilita One", LILITA),
            Role::MenuText | Role::SmallText => ("Inter", INTER),
            Role::MenuTextBold | Role::GameText => ("Inter SemiBold", INTER_SEMIBOLD),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    BuiltIn(&'static str),
    File(PathBuf),
}

#[derive(Clone)]
pub struct LoadedFont {
    pub source: Source,
    pub bytes: Arc<Vec<u8>>,
    pub font: FontArc,
}

/// The font of every role.
#[derive(Clone)]
pub struct FontSet {
    fonts: Vec<LoadedFont>,
    /// Font files that could not be read (the built-in font is used instead).
    pub errors: Vec<String>,
}

impl FontSet {
    /// Loads the fonts from `dir` (the rework folder's `fonts/`), falling back
    /// to the built-in font of a role when there is no file for it.
    pub fn load(dir: &Path) -> Self {
        let mut errors = Vec::new();
        let fonts = Role::ALL
            .into_iter()
            .map(|role| {
                if let Some(path) = file_for(dir, role) {
                    match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| {
                        FontArc::try_from_vec(bytes.clone()).map(|font| (bytes, font)).map_err(|e| e.to_string())
                    }) {
                        Ok((bytes, font)) => return LoadedFont { source: Source::File(path), bytes: Arc::new(bytes), font },
                        Err(e) => errors.push(format!("{}: {e}", path.display())),
                    }
                }
                let (name, bytes) = role.builtin();
                let font = FontArc::try_from_slice(bytes).expect("built-in font");
                LoadedFont { source: Source::BuiltIn(name), bytes: Arc::new(bytes.to_vec()), font }
            })
            .collect();
        Self { fonts, errors }
    }

    pub fn get(&self, role: Role) -> &LoadedFont {
        &self.fonts[Role::ALL.iter().position(|r| *r == role).unwrap_or(0)]
    }
}

/// The font file for a role in `dir`: `<role>.ttf` or `<role>.otf`, any case.
pub fn file_for(dir: &Path, role: Role) -> Option<PathBuf> {
    std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(|p| {
        p.is_file()
            && p.file_stem().is_some_and(|s| s.eq_ignore_ascii_case(role.key()))
            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ttf") || e.eq_ignore_ascii_case("otf"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_named_after_the_role_replaces_the_builtin() {
        let dir = std::env::temp_dir().join(format!("rh-fonts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // any valid font will do: use a built-in one under the role's name
        std::fs::write(dir.join("GAME_TEXT.ttf"), Role::Titles.builtin().1).unwrap();
        std::fs::write(dir.join("titles.otf"), b"not a font").unwrap();
        let set = FontSet::load(&dir);
        assert_eq!(set.get(Role::GameText).source, Source::File(dir.join("GAME_TEXT.ttf")));
        assert_eq!(set.get(Role::MenuText).source, Source::BuiltIn("Inter"));
        // a broken file falls back to the built-in font and is reported
        assert_eq!(set.get(Role::Titles).source, Source::BuiltIn("Lilita One"));
        assert_eq!(set.errors.len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
