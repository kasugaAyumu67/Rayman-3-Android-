//! The fix: data that stays loaded in every level (`fix.lvl`). Its header
//! holds the level list, the game's text in every language, the fix
//! textures, the characters that are always loaded (Rayman, Globox, the
//! camera...) and the menu.
//!
//! Header layout (Rayman 3 PC; memory offsets from 0):
//!
//! ```text
//! 4 × u32, 0x18 timestamp text, 7 × u32
//! ptr  identity matrix
//! text tables: u32, u32, u16 language count, u16, ptr languages, ptr misc
//! u32  level count, u32 save slot count
//! save slots: count × 0xC name, then count × 0xC map name
//! levels: count × 0x1E name, 2 × 0x1E empty, 0x1E first level
//! u32 if at a multiple of 4, else u16
//! u32  language count, ptr language names (each 0x14 name, 0x14 own name)
//! u32  texture count, count × ptr texture, count × u32 memory channel
//! input: 0x16BC, u32 entry action count, ptr entry actions, 0x418
//! ptr  key and pad names, 0x100 entry action state
//! u32  character count, count × ptr character
//! 0xDC random table
//! u32  sound event index, ptr sound event table
//! fonts: u8 bitmap count, u8 font count, fonts × (256 × 14-byte glyph,
//!        200 × 6-byte kerning pair, u16), align 4, bitmaps × ptr
//! 0x18 video table
//! u32  music marker count × 0x28, 0x20C menu data
//! 4 × ptr menu materials, 35 × ptr menu pages
//! ptr  animation bank
//! ```

use super::memory::{Cursor, FileId, Memory, Ptr};
use super::TextureInfo;
use super::input::Binding;
use crate::{Error, Result};

/// Text handle offset where language-independent `misc_texts` begin
/// (`FON_fn_szGetTextPointerForHandle`: handles `>= 20000` index `misc_texts[id - 20000]`).
pub const MISC_TEXT_OFFSET: u32 = 20_000;

/// A text table: the game's strings in one language.
#[derive(Debug, Clone, Default)]
pub struct TextTable {
    pub entries: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Language {
    /// The language's name in English, e.g. "English".
    pub name: String,
    /// Its name in itself, e.g. "Deutsch".
    pub own_name: String,
    pub texts: TextTable,
}

#[derive(Debug, Clone)]
pub struct Fix {
    pub timestamp: String,
    /// The game's level list, in its order.
    pub levels: Vec<String>,
    /// The level the game starts with.
    pub first_level: String,
    pub languages: Vec<Language>,
    /// Text not tied to a language.
    pub misc_texts: TextTable,
    pub textures: Vec<Option<TextureInfo>>,
    /// Characters that live in the fix.
    pub characters: Vec<Ptr>,
    pub font_count: u8,
    pub menu_pages: Vec<Option<Ptr>>,
    pub animation_bank: Option<Ptr>,
    /// The game's input actions (what scripts test with `PressedBut` and co).
    pub entry_actions: Vec<EntryAction>,
    /// Bink video lookup table (`(logical_name, filename)`, e.g. `("Video3", "menu10.bik")`).
    pub videos: Vec<(String, String)>,
}

/// An input action (0x1C bytes): u32 keyword count, ptr keywords (the
/// default binding, as a small tree of input functions), ptr name, ptr
/// second name, i32 (−2), u32, u8 active, 3 bytes. Scripts name actions by
/// their address.
#[derive(Debug, Clone)]
pub struct EntryAction {
    pub at: Ptr,
    pub name: String,
    pub name2: String,
    /// What makes it happen, in prefix order (see [`Keyword`]).
    pub keywords: Vec<Keyword>,
    /// The same, as a formula; `None` for the engine's debug actions,
    /// which have no keywords.
    pub binding: Option<Binding>,
}

/// An element of an input action's binding (12 bytes): u16 code (a
/// function's index, or a key code, or a number), u16, u32, u32. The
/// first word is also read whole, as a number or as the address of another
/// action.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyword {
    pub code: u16,
    pub value: i32,
    pub pointer: Option<Ptr>,
}

impl EntryAction {
    fn read(mem: &Memory, at: Ptr) -> Result<EntryAction> {
        let mut c = mem.cursor(at);
        let count = c.u32()?;
        let words = c.ptr()?;
        let text = |p: Option<Ptr>| -> Result<String> { p.map_or(Ok(String::new()), |p| mem.cursor(p).c_str()) };
        let name = text(c.ptr()?)?;
        let name2 = text(c.ptr()?)?;
        let mut keywords = Vec::new();
        if let Some(words) = words {
            for i in 0..count.min(256) {
                let at = words.add(i * 12);
                let mut c = mem.cursor(at);
                let code = c.u16()?;
                let value = mem.cursor(at).u32()? as i32;
                keywords.push(Keyword { code, value, pointer: mem.pointer_at(at) });
            }
        }
        let binding = Binding::parse(&keywords).map_err(|e| Error::Format(format!("input action {name}: {e}")))?;
        Ok(EntryAction { at, name, name2, keywords, binding })
    }
}

impl Fix {
    pub fn read(mem: &Memory) -> Result<Fix> {
        let mut c = mem.cursor(Ptr::new(FileId::Fix, 0));
        c.skip(16)?;
        let timestamp = c.fixed_str(0x18)?.trim_end().to_string();
        c.skip(7 * 4)?;
        let _identity_matrix = c.ptr()?;

        // text tables (read after the header)
        c.skip(8)?;
        let num_text_languages = c.u16()?;
        c.u16()?;
        let text_languages = c.ptr()?;
        let text_misc = c.ptr()?;

        let num_levels = c.u32()? as usize;
        let num_save_slots = c.u32()? as usize;
        c.skip(num_save_slots * 0xC * 2)?;
        let levels = (0..num_levels).map(|_| c.fixed_str(0x1E)).collect::<Result<Vec<_>>>()?;
        c.skip(0x1E * 2)?;
        let first_level = c.fixed_str(0x1E)?;
        if c.pos().offset % 4 == 0 {
            c.u32()?;
        } else {
            c.u16()?;
        }

        let num_languages = c.u32()? as usize;
        let language_names = c.ptr()?;

        let num_textures = c.u32()? as usize;
        let texture_ptrs = (0..num_textures).map(|_| c.ptr()).collect::<Result<Vec<_>>>()?;
        c.skip(num_textures * 4)?; // memory channel of each: 0 or 8
        let textures = texture_ptrs.into_iter().map(|p| p.map(|p| TextureInfo::read(mem, p)).transpose()).collect::<Result<Vec<_>>>()?;

        // input
        c.skip(0x16BC)?;
        let num_entry_actions = c.u32()? as usize;
        let entry_actions_at = c.ptr_some("entry actions")?;
        c.skip(0x418)?;
        let entry_actions = (0..num_entry_actions).map(|i| EntryAction::read(mem, entry_actions_at.add((i * 0x1C) as u32))).collect::<Result<Vec<_>>>()?;
        // the key and pad name table holds values that aren't relocated; skip it
        c.skip(4)?;
        c.skip(0x100)?;

        let num_characters = c.u32()? as usize;
        let characters = (0..num_characters).map(|_| c.ptr_some("character")).collect::<Result<Vec<_>>>()?;
        c.skip(0xDC)?;
        c.u32()?;
        c.ptr()?; // sound event table

        // fonts (the engine draws text from font files; read past them)
        let num_bitmaps = c.u8()?;
        let font_count = c.u8()?;
        c.skip(font_count as usize * (256 * 14 + 200 * 6 + 2))?;
        c.align(4);
        for _ in 0..num_bitmaps {
            c.ptr()?;
        }

        // 0x18 video table: u32 count, u32 capacity, u32 pad, ptr entries, u32 pad, u32 pad.
        let num_videos = c.u32()? as usize;
        c.skip(8)?;
        let videos_at = c.ptr()?;
        c.skip(8)?;
        let mut videos = Vec::new();
        if let Some(at) = videos_at {
            let mut vc = mem.cursor(at);
            for _ in 0..num_videos.min(128) {
                let name_p = vc.ptr()?;
                let file_p = vc.ptr()?;
                if let (Some(np), Some(fp)) = (name_p, file_p) {
                    if let (Ok(name), Ok(file)) = (mem.cursor(np).c_str(), mem.cursor(fp).c_str()) {
                        if !name.is_empty() && !file.is_empty() {
                            videos.push((name, file));
                        }
                    }
                }
            }
        }
        let num_music_markers = c.u32()? as usize;
        c.skip(num_music_markers * 0x28 + 0x20C)?;
        for _ in 0..4 {
            c.ptr()?; // menu materials
        }
        let menu_pages = (0..35).map(|_| c.ptr()).collect::<Result<Vec<_>>>()?;
        let animation_bank = c.ptr()?;

        let mut languages = Vec::with_capacity(num_languages);
        let mut names = language_names.map(|p| mem.cursor(p));
        let mut tables = text_languages.map(|p| mem.cursor(p));
        for i in 0..num_languages.max(num_text_languages as usize) {
            let (name, own_name) = match names.as_mut().filter(|_| i < num_languages) {
                Some(n) => (n.fixed_str(0x14)?, n.fixed_str(0x14)?),
                None => (format!("Language {i}"), String::new()),
            };
            let texts = match tables.as_mut().filter(|_| i < num_text_languages as usize) {
                Some(t) => read_text_table(&mut *t)?,
                None => TextTable::default(),
            };
            languages.push(Language { name, own_name, texts });
        }
        let misc_texts = match text_misc {
            Some(p) => read_text_table(&mut mem.cursor(p))?,
            None => TextTable::default(),
        };

        Ok(Fix { timestamp, levels, first_level, languages, misc_texts, textures, characters, font_count, menu_pages, animation_bank, entry_actions, videos })
    }
}

/// `ptr strings, u16 capacity, u16 count`; the strings are `count` pointers.
fn read_text_table(c: &mut Cursor) -> Result<TextTable> {
    let strings = c.ptr()?;
    c.u16()?;
    let count = c.u16()? as usize;
    let Some(strings) = strings else {
        return Ok(TextTable::default());
    };
    let mem = c.memory();
    let mut s = mem.cursor(strings);
    let entries = (0..count)
        .map(|_| match s.ptr()? {
            Some(p) => mem.cursor(p).c_str(),
            None => Ok(String::new()),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TextTable { entries })
}
