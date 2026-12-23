//! The memory image of a level: `fix.lvl`, `<level>.lvl` and `transit.lvl`
//! with their pointers relocated.
//!
//! Each `.lvl` file is a block of the game's memory saved to disk. Its first 4
//! bytes are not part of the block: memory offset X is at file offset X + 4.
//! Pointers inside are stored as offsets into one of the files, and the
//! matching `.ptr` file says where they are and which file they point into:
//!
//! ```text
//! u32 count
//! count × (i32 target file, u32 location)
//!     the u32 at `location` in this file is an offset in the target file
//! then, to the end of the file, 16-byte fill-ins:
//!     (u32 location, i32 file, u32 offset, i32 target file)
//!     the pointer at `location` in `file` is `offset` in the target file
//! ```
//!
//! File ids are 0 for the fix, 1 for the level and 2 for the transit file.
//! Fill-ins set pointers in other files than their own: the fix's pointers
//! into the level it is loaded with, for example. The tables are applied in
//! the game's load order (fix, transit, level), each file's fill-ins after its
//! own list, so a later fill-in replaces an earlier one.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use crate::{Error, Result};

/// The files of a level's memory image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FileId {
    Fix,
    Lvl,
    Transit,
}

impl FileId {
    pub const ALL: [FileId; 3] = [FileId::Fix, FileId::Lvl, FileId::Transit];

    /// The id used in `.ptr` files.
    pub fn from_raw(id: i32) -> Option<FileId> {
        match id {
            0 => Some(FileId::Fix),
            1 => Some(FileId::Lvl),
            2 => Some(FileId::Transit),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FileId::Fix => "fix",
            FileId::Lvl => "lvl",
            FileId::Transit => "transit",
        }
    }
}

/// A location in the memory image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ptr {
    pub file: FileId,
    pub offset: u32,
}

impl Ptr {
    pub const fn new(file: FileId, offset: u32) -> Self {
        Self { file, offset }
    }

    pub fn add(self, n: u32) -> Self {
        Self { file: self.file, offset: self.offset + n }
    }
}

impl fmt::Display for Ptr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{:#08x}", self.file.name(), self.offset)
    }
}

impl fmt::Debug for Ptr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

struct MemFile {
    /// The memory block (the file without its first 4 bytes).
    data: Vec<u8>,
    /// Pointer locations in this file and where they point.
    pointers: HashMap<u32, Ptr>,
}

/// The loaded files with their relocation tables.
pub struct Memory {
    files: [Option<MemFile>; 3],
}

/// Bytes before the memory block in every `.lvl` file.
const BASE_OFFSET: usize = 4;

impl Memory {
    /// Loads the fix with a level. `level_dir` is the level's folder inside
    /// the data folder; `None` loads the fix alone.
    pub fn load(data_dir: &Path, level: Option<&str>) -> Result<Self> {
        let mut files: [Option<MemFile>; 3] = [None, None, None];
        let mut tables = Vec::new();
        let mut add = |id: FileId, lvl: &Path, ptr: &Path, files: &mut [Option<MemFile>; 3]| -> Result<()> {
            let bytes = std::fs::read(lvl).map_err(|e| Error::Format(format!("{}: {e}", lvl.display())))?;
            let data = bytes.get(BASE_OFFSET..).unwrap_or_default().to_vec();
            files[id as usize] = Some(MemFile { data, pointers: HashMap::new() });
            let table = std::fs::read(ptr).map_err(|e| Error::Format(format!("{}: {e}", ptr.display())))?;
            tables.push((id, ptr.display().to_string(), table));
            Ok(())
        };
        let fix_lvl = find_child(data_dir, "fix.lvl").unwrap_or_else(|| data_dir.join("fix.lvl"));
        let fix_ptr = find_child(data_dir, "fix.ptr").unwrap_or_else(|| data_dir.join("fix.ptr"));
        add(FileId::Fix, &fix_lvl, &fix_ptr, &mut files)?;
        if let Some(level) = level {
            let dir = find_child(data_dir, level).ok_or_else(|| Error::Format(format!("no level folder {level}")))?;
            let transit = find_child(&dir, "transit.lvl");
            if let Some(transit) = transit.filter(|p| p.metadata().is_ok_and(|m| m.len() > BASE_OFFSET as u64)) {
                let ptr = find_child(&dir, "transit.ptr").ok_or_else(|| Error::Format(format!("{level}: transit.lvl without transit.ptr")))?;
                add(FileId::Transit, &transit, &ptr, &mut files)?;
            }
            let lvl = find_child(&dir, &format!("{level}.lvl")).ok_or_else(|| Error::Format(format!("{level}: no {level}.lvl")))?;
            let ptr = find_child(&dir, &format!("{level}.ptr")).ok_or_else(|| Error::Format(format!("{level}: no {level}.ptr")))?;
            add(FileId::Lvl, &lvl, &ptr, &mut files)?;
        }
        let mut mem = Self { files };
        // `tables` is in load order: fix, transit, level
        for (id, name, table) in &tables {
            mem.apply_table(*id, table).map_err(|e| Error::Format(format!("{name}: {e}")))?;
        }
        Ok(mem)
    }

    fn apply_table(&mut self, own: FileId, table: &[u8]) -> std::result::Result<(), String> {
        let word = |i: usize| -> std::result::Result<u32, String> {
            table.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| "cut short".to_string())
        };
        let count = word(0)? as usize;
        let list_end = 4 + count * 8;
        if list_end > table.len() || (table.len() - list_end) % 16 != 0 {
            return Err(format!("{} bytes do not hold {count} pointers and whole fill-ins", table.len()));
        }
        for i in 0..count {
            let target = self.file_id(word(4 + i * 8)? as i32)?;
            let location = word(8 + i * 8)?;
            let value = self.raw_u32(Ptr::new(own, location)).ok_or_else(|| format!("pointer location {location:#x} outside the file"))?;
            self.set_pointer(Ptr::new(own, location), Ptr::new(target, value))?;
        }
        for at in (list_end..table.len()).step_by(16) {
            let location = word(at)?;
            let file = self.file_id(word(at + 4)? as i32)?;
            let offset = word(at + 8)?;
            let target = self.file_id(word(at + 12)? as i32)?;
            self.set_pointer(Ptr::new(file, location), Ptr::new(target, offset))?;
        }
        Ok(())
    }

    fn file_id(&self, raw: i32) -> std::result::Result<FileId, String> {
        FileId::from_raw(raw).filter(|id| self.files[*id as usize].is_some()).ok_or_else(|| format!("pointer into file {raw}, which is not loaded"))
    }

    fn set_pointer(&mut self, at: Ptr, target: Ptr) -> std::result::Result<(), String> {
        let target_len = self.len(target.file);
        if target.offset as usize > target_len {
            return Err(format!("pointer at {at} to {target}, past the end ({target_len:#x})"));
        }
        if at.offset as usize + 4 > self.len(at.file) {
            return Err(format!("pointer location {at} outside the file"));
        }
        self.files[at.file as usize].as_mut().unwrap().pointers.insert(at.offset, target);
        Ok(())
    }

    pub fn has(&self, file: FileId) -> bool {
        self.files[file as usize].is_some()
    }

    /// Size of a file's memory block (0 when it isn't loaded).
    pub fn len(&self, file: FileId) -> usize {
        self.files[file as usize].as_ref().map_or(0, |f| f.data.len())
    }

    /// Number of relocated pointers in a file.
    pub fn pointer_count(&self, file: FileId) -> usize {
        self.files[file as usize].as_ref().map_or(0, |f| f.pointers.len())
    }

    /// The pointer stored at `at`, if the relocation tables have one there.
    pub fn pointer_at(&self, at: Ptr) -> Option<Ptr> {
        self.files[at.file as usize].as_ref()?.pointers.get(&at.offset).copied()
    }

    fn raw_u32(&self, at: Ptr) -> Option<u32> {
        let data = &self.files[at.file as usize].as_ref()?.data;
        let i = at.offset as usize;
        data.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn cursor(&self, at: Ptr) -> Cursor<'_> {
        Cursor { mem: self, pos: at }
    }
}

/// A directory entry by name, ignoring case (the files' case varies).
fn find_child(dir: &Path, name: &str) -> Option<std::path::PathBuf> {
    let exact = dir.join(name);
    if exact.exists() {
        return Some(exact);
    }
    std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(name)))
}

/// Reads values from the memory image. Every pointer read is checked against
/// the relocation tables, so a misread structure shows up as an error at the
/// first pointer that isn't one.
#[derive(Clone)]
pub struct Cursor<'m> {
    mem: &'m Memory,
    pos: Ptr,
}

impl<'m> Cursor<'m> {
    pub fn pos(&self) -> Ptr {
        self.pos
    }

    pub fn memory(&self) -> &'m Memory {
        self.mem
    }

    fn error(&self, what: impl fmt::Display) -> Error {
        Error::Format(format!("at {}: {what}", self.pos))
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'m [u8]> {
        let data = match &self.mem.files[self.pos.file as usize] {
            Some(f) => &f.data,
            None => return Err(self.error("file not loaded")),
        };
        let start = self.pos.offset as usize;
        let slice = data.get(start..start + n).ok_or_else(|| self.error(format!("reading {n} bytes runs past the end ({:#x})", data.len())))?;
        self.pos.offset += n as u32;
        Ok(slice)
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.bytes(n).map(|_| ())
    }

    pub fn align(&mut self, n: u32) {
        self.pos.offset = self.pos.offset.div_ceil(n) * n;
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// A pointer: `None` for a null pointer, an error for a value that the
    /// relocation tables don't know.
    pub fn ptr(&mut self) -> Result<Option<Ptr>> {
        let at = self.pos;
        let raw = self.u32()?;
        match self.mem.pointer_at(at) {
            Some(p) => Ok(Some(p)),
            None if raw == 0 => Ok(None),
            None => Err(Error::Format(format!("at {at}: {raw:#x} is not a pointer"))),
        }
    }

    /// A pointer that must not be null.
    pub fn ptr_some(&mut self, what: &str) -> Result<Ptr> {
        let at = self.pos;
        self.ptr()?.ok_or_else(|| Error::Format(format!("at {at}: {what} is null")))
    }

    /// Text in a fixed-size field, up to the first zero byte.
    pub fn fixed_str(&mut self, n: usize) -> Result<String> {
        let b = self.bytes(n)?;
        Ok(decode_text(&b[..b.iter().position(|&c| c == 0).unwrap_or(n)]))
    }

    /// Zero-terminated text.
    pub fn c_str(&mut self) -> Result<String> {
        const MAX: usize = 1 << 16;
        let start = self.pos;
        let mut out = Vec::new();
        loop {
            let c = self.u8()?;
            if c == 0 {
                return Ok(decode_text(&out));
            }
            out.push(c);
            if out.len() > MAX {
                return Err(Error::Format(format!("at {start}: text longer than {MAX} bytes")));
            }
        }
    }

    /// The header of a linked list: first element, last element (for double
    /// lists) and count.
    pub fn list(&mut self) -> Result<ListHeader> {
        Ok(ListHeader { head: self.ptr()?, tail: self.ptr()?, count: self.u32()? })
    }

    /// A transformation matrix (4×4 floats by column, then a scale vector).
    pub fn matrix(&mut self) -> Result<Transform> {
        let kind = self.u32()?;
        let mut columns = [[0.0; 4]; 4];
        for col in &mut columns {
            for v in col.iter_mut() {
                *v = self.f32()?;
            }
        }
        let mut scale = [0.0; 4];
        for v in &mut scale {
            *v = self.f32()?;
        }
        Ok(Transform { kind, columns, scale })
    }
}

/// A double linked list's header as it is stored in a structure.
#[derive(Debug, Clone, Copy, Default)]
pub struct ListHeader {
    pub head: Option<Ptr>,
    pub tail: Option<Ptr>,
    pub count: u32,
}

/// A transformation as the engine stores it, in its own axes (Z up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub kind: u32,
    /// 4×4 matrix, by column; the last column is the position.
    pub columns: [[f32; 4]; 4],
    pub scale: [f32; 4],
}

impl Transform {
    pub fn position(&self) -> [f32; 3] {
        let c = self.columns[3];
        [c[0], c[1], c[2]]
    }
}

/// The game's text is Windows-1252.
pub fn decode_text(bytes: &[u8]) -> String {
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–',
        '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
    ];
    bytes.iter().map(|&b| if (0x80..0xa0).contains(&b) { HIGH[(b - 0x80) as usize] } else { b as char }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(data: Vec<u8>, pointers: &[(u32, Ptr)]) -> Memory {
        let f = MemFile { data, pointers: pointers.iter().copied().collect() };
        Memory { files: [Some(f), None, None] }
    }

    #[test]
    fn pointers_must_be_in_the_table() {
        let mem = memory(vec![8, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0], &[(0, Ptr::new(FileId::Fix, 8))]);
        let mut c = mem.cursor(Ptr::new(FileId::Fix, 0));
        assert_eq!(c.ptr().unwrap(), Some(Ptr::new(FileId::Fix, 8)));
        assert_eq!(c.ptr().unwrap(), None);
        assert!(c.ptr().is_err(), "5 is not a relocated pointer");
        assert!(c.u8().is_err(), "past the end");
    }

    #[test]
    fn tables_relocate_and_fill_in() {
        let mut mem = Memory {
            files: [
                Some(MemFile { data: vec![0; 16], pointers: HashMap::new() }),
                Some(MemFile { data: vec![4, 0, 0, 0, 0, 0, 0, 0], pointers: HashMap::new() }),
                None,
            ],
        };
        let mut table = Vec::new();
        for w in [1u32, 0, 0] {
            table.extend(w.to_le_bytes()); // one pointer: at lvl 0, into the fix
        }
        for w in [12u32, 0, 4, 1] {
            table.extend(w.to_le_bytes()); // fill-in: fix 12 points to lvl 4
        }
        mem.apply_table(FileId::Lvl, &table).unwrap();
        assert_eq!(mem.pointer_at(Ptr::new(FileId::Lvl, 0)), Some(Ptr::new(FileId::Fix, 4)));
        assert_eq!(mem.pointer_at(Ptr::new(FileId::Fix, 12)), Some(Ptr::new(FileId::Lvl, 4)));
        // a pointer into a file that isn't loaded is an error
        let bad: Vec<u8> = [1u32, 2, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(mem.apply_table(FileId::Lvl, &bad).is_err());
    }

    #[test]
    fn text_is_windows_1252() {
        assert_eq!(decode_text(b"C\x9cur \xe0 \x80"), "Cœur à €");
    }
}
