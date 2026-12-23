//! Readers for the data files of an installed copy of Rayman 3 (PC).
//!
//! Everything here is written from the files' observable structure; no game
//! data is bundled. Formats so far:
//! - [`cnt`]: texture archives (`tex32_1.cnt`, `tex32_2.cnt`, `vignette.cnt`, ...)
//! - [`gf`]: the textures inside them
//! - [`level`]: levels (`.lvl`/`.ptr`): the relocated memory image, the fix
//!   and level headers, the scene graph
//! - [`sound`]: Ubisoft DARE sound banks (`.HXC`) and audio archives (`Data.hos`, `Data.hst`)
//! - [`install`]: locating the game's data folder

pub mod cnt;
pub mod gf;
pub mod install;
pub mod level;
pub mod sound;

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Format(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Little-endian cursor over a byte slice.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or_else(|| Error::Format(format!("unexpected end of data at {}", self.pos)))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
}
