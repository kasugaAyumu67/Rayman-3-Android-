//! CNT archives: the texture containers (`tex32_1.cnt`, `vignette.cnt`, ...).
//!
//! Layout (little endian):
//! ```text
//! i32 directory count, i32 file count
//! u8  names obfuscated (XOR), u8 has checksum byte, u8 XOR key for names
//! directories: i32 length, name bytes
//! [u8 checksum]                       if the checksum flag is set
//! files: i32 directory index (-1 = root), i32 length, name bytes,
//!        [u8; 4] XOR key for the file data, u32 checksum, i32 offset, i32 size
//! ```
//! File data is XOR'd byte by byte with its 4-byte key (byte i with key[i % 4]).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use crate::{Error, Reader, Result};

#[derive(Debug, Clone)]
pub struct CntEntry {
    /// Directory and file name joined with '/', e.g. `wood/wood_wood.gf`.
    pub path: String,
    pub offset: u32,
    pub size: u32,
    pub checksum: u32,
    xor_key: [u8; 4],
}

impl CntEntry {
    /// File name without directory.
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }

    /// Directory part ("" for the root).
    pub fn dir(&self) -> &str {
        self.path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
    }
}

pub struct CntArchive {
    file: Mutex<File>,
    entries: Vec<CntEntry>,
}

impl CntArchive {
    /// Reads the directory of an archive. File contents are read on demand.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        // the directory sits at the start; read enough to cover it, then parse
        let mut head = vec![0u8; len.min(4 << 20) as usize];
        file.read_exact(&mut head)?;
        let entries = parse_directory(&head, len)?;
        Ok(Self { file: Mutex::new(file), entries })
    }

    pub fn entries(&self) -> &[CntEntry] {
        &self.entries
    }

    pub fn find(&self, path: &str) -> Option<&CntEntry> {
        self.entries.iter().find(|e| e.path.eq_ignore_ascii_case(path))
    }

    /// Reads and de-obfuscates one file.
    pub fn read(&self, entry: &CntEntry) -> Result<Vec<u8>> {
        let mut data = vec![0u8; entry.size as usize];
        {
            let mut f = self.file.lock().map_err(|_| Error::Format("archive lock poisoned".into()))?;
            f.seek(SeekFrom::Start(entry.offset as u64))?;
            f.read_exact(&mut data)?;
        }
        if entry.xor_key != [0; 4] {
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= entry.xor_key[i & 3];
            }
        }
        Ok(data)
    }
}

fn parse_directory(head: &[u8], file_len: u64) -> Result<Vec<CntEntry>> {
    let mut r = Reader::new(head);
    let dir_count = r.i32()?;
    let file_count = r.i32()?;
    if !(0..=10_000).contains(&dir_count) || !(0..=1_000_000).contains(&file_count) {
        return Err(Error::Format(format!("not a CNT archive ({dir_count} dirs, {file_count} files)")));
    }
    let obfuscated = r.u8()? != 0;
    let has_checksum = r.u8()? != 0;
    let key = r.u8()?;
    let name = |r: &mut Reader| -> Result<String> {
        let len = r.i32()?;
        if !(0..=1024).contains(&len) {
            return Err(Error::Format(format!("bad name length {len}")));
        }
        let bytes = r.bytes(len as usize)?;
        Ok(bytes.iter().map(|&b| (if obfuscated { b ^ key } else { b }) as char).collect())
    };
    let mut dirs = Vec::with_capacity(dir_count as usize);
    for _ in 0..dir_count {
        dirs.push(name(&mut r)?.replace('\\', "/"));
    }
    if has_checksum {
        r.u8()?;
    }
    let mut entries = Vec::with_capacity(file_count as usize);
    for _ in 0..file_count {
        let dir = r.i32()?;
        let file = name(&mut r)?;
        let xor_key: [u8; 4] = r.bytes(4)?.try_into().unwrap();
        let checksum = r.u32()?;
        let offset = r.u32()?;
        let size = r.u32()?;
        if offset as u64 + size as u64 > file_len {
            return Err(Error::Format(format!("{file}: data past the end of the archive")));
        }
        let path = match usize::try_from(dir).ok().and_then(|d| dirs.get(d)) {
            Some(d) if !d.is_empty() => format!("{d}/{file}"),
            _ => file,
        };
        entries.push(CntEntry { path, offset, size, checksum, xor_key });
    }
    Ok(entries)
}
