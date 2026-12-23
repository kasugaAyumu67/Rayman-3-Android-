//! Real-time in-engine cutscenes (`CIN_tdstCinematiqueManager`).
//!
//! Each level's header points to a `CIN_tdstCinematiqueManager` listing named
//! [`Cinematique`] sequences (`cine_intro17_01`, `cine_intro17_02a`, ...).
//! Each sequence contains one [`CineTrack`] per participating character,
//! referencing an `a3d` animation index in the level's first animation bank
//! (`Characters::banks[1]`), a reference `SuperObject` origin (`ref_node`),
//! timed events (voice cues, fade cues, sound effects), and end-of-track
//! state/behavior transitions.
//!
//! Binary layout (Rayman 3 PC relocated memory):
//! ```text
//! manager:     list<Cinematique> (+0x00: head, tail, count)
//! cinematique: list<CineTrack> (+0x00), ptr next (+0x0C), ptr prev (+0x10),
//!              ptr header (+0x14), 2 × u32, char[0x100] name (+0x20)
//! track:       u32, ptr track_data (+0x04), u32, char[0x100] name (+0x0C),
//!              ptr perso (+0x10C), ptr end_state (+0x110), ptr hide_state (+0x114),
//!              ..., ptr ref_node (+0x124), ..., ptr end_comport (+0x140),
//!              ..., ptr next (+0x184)
//! track_data:  u16 frames (+0x00), u8 fps (+0x02), u8 channels (+0x03),
//!              ptr events_hdr (+0x04), u32 (+0x08),
//!              u16 a3d_index (+0x0C), u16 num_events (+0x0E),
//!              followed by num_events × 12-byte events (ptr what, u16 id, u16 frame, i16 channel, u16)
//! ```

use super::memory::{Memory, Ptr};
use super::Level;
use crate::Result;

/// One timed event on a cutscene track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CineEvent {
    pub id: u16,
    pub frame: u16,
    pub channel: i16,
    /// First two u32s at `what` when present (`code == 0xfffffffd` carries a
    /// sound/script tag in `kind`).
    pub code: u32,
    pub kind: u32,
}

/// One actor's animation track inside a [`Cinematique`].
#[derive(Debug, Clone)]
pub struct CineTrack {
    pub name: String,
    /// SuperObject / Perso pointer of the participating actor.
    pub perso: Option<Ptr>,
    /// State to enter when the track finishes.
    pub end_state: Option<Ptr>,
    /// Alternate/hidden state stored on the track (`+0x114`).
    pub hide_state: Option<Ptr>,
    /// True when this track runs as a sub-animation overlay (`+0x12D != 0`;
    /// `Rayman3.exe` `0x45edfc..0x45ee0b`) rather than replacing the actor's
    /// main state with `hide_state`.
    pub is_overlay: bool,
    /// Origin `SuperObject` whose world transform anchors the track's animation.
    pub ref_node: Option<Ptr>,
    /// Channel index whose final world transform is copied onto the actor when
    /// the track ends (`+0x128 != 0`, channel index at `+0x12A`; `Rayman3.exe`
    /// `0x45ea17..0x45ea6b`). `None` leaves the actor at its current transform.
    pub end_channel: Option<u16>,
    /// AI rule (`Comport`) to switch the actor to when the track starts (`+0x12E != 0`, `+0x130`).
    pub start_comport: Option<Ptr>,
    /// AI reflex (`Comport`) to switch the actor to when the track starts (`+0x134 != 0`, `+0x138`).
    pub start_reflex: Option<Ptr>,
    /// AI rule (`Comport`) to switch the actor to when the track finishes (`+0x13C != 0`).
    pub end_comport: Option<Ptr>,
    /// AI reflex (`Comport`) to switch the actor to when the track finishes (`+0x144 != 0`).
    pub end_reflex: Option<Ptr>,
    /// Set `custom_bits::NO_AI` (`0x10000`) while this track plays (`+0x11C != 0`;
    /// `Rayman3.exe` `0x45efe8..0x45f008`). Prevents normal enemy AI (such as
    /// `ODA_mBaffeSimple.rule[1]`'s `ChangeSightingAccordingTime` during
    /// `intro_15` `cine_intro15_03c`) from rotating the cutscene root transform.
    pub disable_ai: bool,
    /// Set `custom_bits::NO_MECHANICS` (`0x8000`) while this track plays (`+0x11D != 0`;
    /// `Rayman3.exe` `0x45f00b..0x45f018`).
    pub disable_mechanics: bool,
    /// Clear `custom_bits::NO_AI` when the track finishes (`+0x11C != 0 && +0x11E == 0`;
    /// `Rayman3.exe` `0x45e9c7..0x45e9e2`).
    pub restore_ai_on_end: bool,
    /// Clear `custom_bits::NO_MECHANICS` when the track finishes (`+0x11D != 0 && +0x11F == 0`;
    /// `Rayman3.exe` `0x45e9e8..0x45ea05`).
    pub restore_mechanics_on_end: bool,
    /// DARE music/ambiance event attached to this cutscene track (`+0x158`).
    pub music_event: Option<u32>,
    /// Total animation frames in this track.
    pub frames: u16,
    /// Playback frame rate (frames per second, typically 30).
    pub fps: u8,
    /// Index into the level's animation bank (`Characters::banks[1]`).
    pub a3d: u16,
    pub events: Vec<CineEvent>,
    /// Level `SuperObject` IPOs animated by channels of this track (`+0x178`
    /// doubly-linked list of `(spo_ptr, channel_id)`, e.g. `Knaar_10`
    /// `cine_kna10_03`'s 10 breakable stone wall chunks `nodes 163..172` on
    /// channels `50..=59`).
    pub spo_links: Vec<(Ptr, i16)>,
}

/// One named in-engine cutscene (`StartCine("cine_intro17_01")`).
#[derive(Debug, Clone)]
pub struct Cinematique {
    pub name: String,
    pub tracks: Vec<CineTrack>,
}

/// All cutscenes defined in a level's `CIN_tdstCinematiqueManager`.
#[derive(Debug, Clone, Default)]
pub struct Cinematics {
    pub entries: Vec<Cinematique>,
}

impl Cinematics {
    /// Reads all cutscenes from `level.header.cinematics`, returning an empty
    /// table when the level has no cinematic manager.
    pub fn read(level: &Level) -> Result<Cinematics> {
        let Some(mgr) = level.header.cinematics else {
            return Ok(Cinematics::default());
        };
        let mem = &level.memory;
        let list = match mem.cursor(mgr).list() {
            Ok(l) => l,
            Err(_) => return Ok(Cinematics::default()),
        };
        let mut entries = Vec::new();
        let mut cur = list.head;
        let limit = (list.count as usize).min(256);
        for _ in 0..limit {
            let Some(c) = cur else { break };
            let next = loose_ptr(mem, c.add(0x0C));
            let name = read_cstr_bounded(mem, c.add(0x20), 0x100);
            let tracks = read_tracks(mem, c);
            if !name.is_empty() && !tracks.is_empty() {
                entries.push(Cinematique { name, tracks });
            }
            cur = next;
        }
        Ok(Cinematics { entries })
    }
}

fn read_tracks(mem: &Memory, list_at: Ptr) -> Vec<CineTrack> {
    let Ok(list) = mem.cursor(list_at).list() else { return Vec::new() };
    let mut tracks = Vec::new();
    let mut cur = list.head;
    let limit = (list.count as usize).min(64);
    for _ in 0..limit {
        let Some(t) = cur else { break };
        let next = loose_ptr(mem, t.add(0x184));
        let td = loose_ptr(mem, t.add(0x04));
        let name = read_cstr_bounded(mem, t.add(0x0C), 0x100);
        let perso = loose_ptr(mem, t.add(0x10C));
        let end_state = loose_ptr(mem, t.add(0x110));
        let hide_state = loose_ptr(mem, t.add(0x114));
        let disable_ai = mem.cursor(t.add(0x11C)).u8().unwrap_or(0) != 0;
        let disable_mechanics = mem.cursor(t.add(0x11D)).u8().unwrap_or(0) != 0;
        let restore_ai_on_end = disable_ai && mem.cursor(t.add(0x11E)).u8().unwrap_or(0) == 0;
        let restore_mechanics_on_end = disable_mechanics && mem.cursor(t.add(0x11F)).u8().unwrap_or(0) == 0;
        let use_ref_node = mem.cursor(t.add(0x122)).u8().unwrap_or(0) != 0;
        let ref_node = if use_ref_node { loose_ptr(mem, t.add(0x124)) } else { None };
        let copy_end_channel = mem.cursor(t.add(0x128)).u8().unwrap_or(0) != 0;
        let end_channel = copy_end_channel.then(|| mem.cursor(t.add(0x12A)).u16().unwrap_or(0));
        let is_overlay = mem.cursor(t.add(0x12D)).u8().unwrap_or(0) != 0;
        let has_start_comport = !is_overlay && mem.cursor(t.add(0x12E)).u8().unwrap_or(0) != 0;
        let start_comport = if has_start_comport { loose_ptr(mem, t.add(0x130)) } else { None };
        let has_start_reflex = !is_overlay && mem.cursor(t.add(0x134)).u8().unwrap_or(0) != 0;
        let start_reflex = if has_start_reflex { loose_ptr(mem, t.add(0x138)) } else { None };
        let has_end_comport = mem.cursor(t.add(0x13C)).u8().unwrap_or(0) != 0;
        let end_comport = if has_end_comport { loose_ptr(mem, t.add(0x140)) } else { None };
        let has_end_reflex = mem.cursor(t.add(0x144)).u8().unwrap_or(0) != 0
            && loose_ptr(mem, t.add(0x138)).is_some();
        let end_reflex = if has_end_reflex { loose_ptr(mem, t.add(0x148)) } else { None };
        let raw_music = mem.cursor(t.add(0x158)).u32().unwrap_or(0);
        let music_event = (raw_music != 0 && raw_music != u32::MAX && raw_music >= 0x100).then_some(raw_music);
        let spo_links = read_spo_links(mem, t.add(0x178));
        if let Some(td) = td {
            if let Ok((frames, fps, a3d, events)) = read_track_data(mem, td) {
                tracks.push(CineTrack {
                    name,
                    perso,
                    end_state,
                    hide_state,
                    is_overlay,
                    ref_node,
                    end_channel,
                    start_comport,
                    start_reflex,
                    end_comport,
                    end_reflex,
                    disable_ai,
                    disable_mechanics,
                    restore_ai_on_end,
                    restore_mechanics_on_end,
                    music_event,
                    frames,
                    fps: if fps == 0 { 30 } else { fps },
                    a3d,
                    events,
                    spo_links,
                });
            }
        }
        cur = next;
    }
    tracks
}

fn read_track_data(mem: &Memory, td: Ptr) -> Result<(u16, u8, u16, Vec<CineEvent>)> {
    let mut c = mem.cursor(td);
    let frames = c.u16()?;
    let fps = c.u8()?;
    let _channels = c.u8()?;
    let events_hdr = loose_ptr(mem, td.add(0x04));
    let mut a = mem.cursor(td.add(0x0C));
    let a3d = a.u16()?;
    let num_events = if events_hdr.is_some() { a.u16()? } else { 0 };
    let mut events = Vec::new();
    let count = (num_events as usize).min(256);
    if count > 0 {
        let base = td.add(0x10);
        for i in 0..count {
            let e = base.add((i * 12) as u32);
            let what = loose_ptr(mem, e);
            let mut ec = mem.cursor(e.add(4));
            let (Ok(id), Ok(frame), Ok(channel)) = (ec.u16(), ec.u16(), ec.u16()) else { break };
            let (code, kind) = match what {
                Some(w) => {
                    let mut wc = mem.cursor(w);
                    match (wc.u32(), wc.u32()) {
                        (Ok(code), Ok(kind)) => (code, kind),
                        _ => (0, 0),
                    }
                }
                None => (0, 0),
            };
            events.push(CineEvent { id, frame, channel: channel as i16, code, kind });
        }
    }
    Ok((frames, fps, a3d, events))
}

fn read_spo_links(mem: &Memory, list_at: Ptr) -> Vec<(Ptr, i16)> {
    let Ok(list) = mem.cursor(list_at).list() else { return Vec::new() };
    let mut links = Vec::new();
    let mut cur = list.head;
    let limit = (list.count as usize).min(128);
    for _ in 0..limit {
        let Some(n) = cur else { break };
        let spo = loose_ptr(mem, n);
        let ch = mem.cursor(n.add(4)).u32().ok().and_then(|v| i16::try_from(v).ok());
        if let (Some(spo), Some(ch)) = (spo, ch) {
            links.push((spo, ch));
        }
        cur = loose_ptr(mem, n.add(8));
    }
    links
}

fn loose_ptr(mem: &Memory, at: Ptr) -> Option<Ptr> {
    mem.cursor(at).ptr().ok().flatten()
}

fn read_cstr_bounded(mem: &Memory, at: Ptr, max: usize) -> String {
    let mut c = mem.cursor(at);
    let mut bytes = Vec::new();
    for _ in 0..max {
        match c.u8() {
            Ok(0) | Err(_) => break,
            Ok(b) => bytes.push(b),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}
