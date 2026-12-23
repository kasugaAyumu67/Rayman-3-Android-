//! Sectors and their lights. A sector node's data (Rayman 3 PC):
//!
//! ```text
//! 0x00 list characters
//! 0x0C list static lights   entries: ptr light, ptr next
//! 0x18 list dynamic lights
//! 0x24 list graphic sectors, 0x30 list collision sectors,
//! 0x3C list activity sectors, 0x48 list sound sectors, 0x54 list
//! 0x60 border: 3 × f32 min, 3 × f32 max
//! 0x78 u32, u8 virtual, u8, u8, u8 priority, u32, u8
//! ```
//!
//! (Every list is a double list header: ptr first, ptr last, u32 count.)
//!
//! A light (0x110 bytes):
//!
//! ```text
//! 0x00 u8 on, u8 casts shadows, u8 rotating, u8 pulsing, u32
//! 0x08 u16 type (1 parallel, 2 spherical, 3 hotspot, 4 ambient,
//!      5 parallel within a box, 6 fog, 7 parallel other, 8 sphere other)
//! 0x0C f32 far, f32 near, f32 little alpha / fog infinite,
//!      f32 big alpha / fog blend near, f32 rotation step, f32 pulse step,
//!      f32 pulse range, f32 rotation angle, f32
//! 0x30 transformation (matrix), 4 × u32, 2 × u32
//! 0x9C 4 × f32 colour, f32 shadow intensity, 4 × u8 flags,
//!      5 × (3 × f32) inner min, outer min, inner max, outer max, outer centre,
//!      f32, f32 intensity min / fog blend far, f32 intensity max
//! 0xFC 4 × f32 background colour, u32
//! ```
//!
//! A fog light also sets the colour the screen is cleared to, so levels
//! without sky geometry (swamp_60) show that colour behind everything.

use std::collections::HashMap;

use super::memory::{Memory, Ptr, Transform};
use super::scene::{NodeId, NodeKind, Scene};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightKind {
    Parallel,
    Spherical,
    Hotspot,
    Ambient,
    ParallelInBox,
    Fog,
    Other(u16),
}

impl LightKind {
    fn from_raw(v: u16) -> LightKind {
        match v {
            1 => LightKind::Parallel,
            2 => LightKind::Spherical,
            3 => LightKind::Hotspot,
            4 => LightKind::Ambient,
            5 => LightKind::ParallelInBox,
            6 => LightKind::Fog,
            v => LightKind::Other(v),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Light {
    pub at: Ptr,
    pub on: bool,
    pub kind: LightKind,
    /// Range: for fog, where it starts and where it is complete.
    pub near: f32,
    pub far: f32,
    /// Fog: how much fog there is at `near` and at `far` (0..1).
    pub fog_blend_near: f32,
    pub fog_blend_far: f32,
    /// Fog: whether everything beyond `far` is fully fogged.
    pub fog_infinite: f32,
    pub transform: Transform,
    pub color: [f32; 4],
    /// Paint-light enable byte at `0xB0` (`Rayman3.exe` `0x49633a`: `0` disables the light).
    pub paint_light: bool,
    /// Object-lighted bitmask at `0xB1` (`Rayman3.exe` `0x501cf0`/`0x496356`):
    /// bit 0 (`0x01`) = static IPO RLI baking, bit 1 (`0x02`) = dynamic characters/persos.
    pub object_lighted: u8,
    pub background_color: [f32; 4],
}

impl Light {
    pub fn read(mem: &Memory, at: Ptr) -> Result<Light> {
        let mut c = mem.cursor(at);
        let on = c.u8()? != 0;
        c.skip(3 + 4)?;
        let kind = LightKind::from_raw(c.u16()?);
        c.u16()?;
        let far = c.f32()?;
        let near = c.f32()?;
        let fog_infinite = c.f32()?;
        let fog_blend_near = c.f32()?;
        c.skip(5 * 4)?;
        let transform = c.matrix()?;
        c.skip(16 + 8)?;
        debug_assert_eq!(c.pos().offset - at.offset, 0x9C);
        let vec4 = |c: &mut super::memory::Cursor| -> Result<[f32; 4]> { Ok([c.f32()?, c.f32()?, c.f32()?, c.f32()?]) };
        let color = vec4(&mut c)?;
        c.skip(4)?; // 0xAC
        debug_assert_eq!(c.pos().offset - at.offset, 0xB0);
        let paint_light = c.u8()? != 0;
        let object_lighted = c.u8()?;
        c.skip(2 + 5 * 12 + 4)?;
        let fog_blend_far = c.f32()?;
        c.f32()?;
        let background_color = vec4(&mut c)?;
        Ok(Light {
            at,
            on,
            kind,
            near,
            far,
            fog_blend_near,
            fog_blend_far,
            fog_infinite,
            transform,
            color,
            paint_light,
            object_lighted,
            background_color,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Sector {
    pub node: NodeId,
    pub lights: Vec<Light>,
    /// Other sectors visible when the viewer/player is inside this sector (`list@0x24`).
    pub graphic_sectors: Vec<NodeId>,
    /// Adjacent sectors whose static geometry collides with actors in this
    /// sector (`list@0x30`, `Rayman3.exe` `0x590620..0x5906f0`).
    pub collision_sectors: Vec<NodeId>,
    /// Adjacent sectors whose actors remain active when the player is in this
    /// sector (`list@0x3C`, `Rayman3.exe` `0x4529f0..0x452a65`).
    pub activity_sectors: Vec<NodeId>,
    /// DARE sound/music transition events fired on entering this sector (`list@0x54`):
    /// `(from_sector, event_id)` where `from_sector == None` matches any previous sector.
    pub sound_transitions: Vec<(Option<NodeId>, u32)>,
    /// Bounding box (min, max).
    pub border: ([f32; 3], [f32; 3]),
    pub priority: u8,
    pub is_virtual: bool,
}

impl Sector {
    pub fn read(mem: &Memory, node: NodeId, at: Ptr) -> Result<Sector> {
        Self::read_with_map(mem, node, at, &HashMap::new())
    }

    fn read_with_map(mem: &Memory, node: NodeId, at: Ptr, by_spo: &HashMap<Ptr, NodeId>) -> Result<Sector> {
        let mut c = mem.cursor(at);
        c.list()?; // 0x00 characters
        let lights_list = c.list()?; // 0x0C static lights
        c.list()?; // 0x18 dynamic lights
        let graphic_list = c.list()?; // 0x24 graphic sectors
        let collision_list = c.list()?; // 0x30 collision sectors
        let activity_list = c.list()?; // 0x3C activity sectors
        c.list()?; // 0x48 sound sectors
        let sound_trans_list = c.list()?; // 0x54 sound/music transition events
        let border = ([c.f32()?, c.f32()?, c.f32()?], [c.f32()?, c.f32()?, c.f32()?]);
        c.u32()?;
        let is_virtual = c.u8()? != 0;
        c.skip(2)?;
        let priority = c.u8()?;

        let mut lights = Vec::new();
        let mut entry = lights_list.head;
        for _ in 0..lights_list.count {
            let Some(e) = entry else { break };
            let mut ec = mem.cursor(e);
            let light = ec.ptr_some("sector light")?;
            lights.push(Light::read(mem, light)?);
            entry = ec.ptr()?;
        }
        if lights.len() != lights_list.count as usize {
            return Err(Error::Format(format!("sector {at}: {} of {} lights linked", lights.len(), lights_list.count)));
        }

        // Graphic visibility sectors (`list@0x24`): entries `[u32 flags, ptr sector_spo, ptr next]`.
        let mut graphic_sectors = Vec::new();
        let mut g_entry = graphic_list.head;
        for _ in 0..graphic_list.count.min(256) {
            let Some(e) = g_entry else { break };
            let mut ec = mem.cursor(e);
            let Ok(_flags) = ec.u32() else { break };
            let Ok(target_spo) = ec.ptr() else { break };
            let Ok(next) = ec.ptr() else { break };
            if let Some(spo) = target_spo {
                if let Some(&target_node) = by_spo.get(&spo) {
                    if !graphic_sectors.contains(&target_node) {
                        graphic_sectors.push(target_node);
                    }
                }
            }
            g_entry = next;
        }

        // Collision sectors (`list@0x30`): entries `[ptr sector_spo, ptr next]` (`Rayman3.exe` `0x59062f`).
        let mut collision_sectors = Vec::new();
        let mut c_entry = collision_list.head;
        for _ in 0..collision_list.count.min(256) {
            let Some(e) = c_entry else { break };
            let mut ec = mem.cursor(e);
            let Ok(target_spo) = ec.ptr() else { break };
            let Ok(next) = ec.ptr() else { break };
            if let Some(spo) = target_spo {
                if let Some(&target_node) = by_spo.get(&spo) {
                    if !collision_sectors.contains(&target_node) {
                        collision_sectors.push(target_node);
                    }
                }
            }
            c_entry = next;
        }

        // Activity sectors (`list@0x3C`): entries `[ptr sector_spo, ptr next]` (`Rayman3.exe` `0x452a10`/`0x452a50`).
        let mut activity_sectors = Vec::new();
        let mut a_entry = activity_list.head;
        for _ in 0..activity_list.count.min(256) {
            let Some(e) = a_entry else { break };
            let mut ec = mem.cursor(e);
            let Ok(target_spo) = ec.ptr() else { break };
            let Ok(next) = ec.ptr() else { break };
            if let Some(spo) = target_spo {
                if let Some(&target_node) = by_spo.get(&spo) {
                    if !activity_sectors.contains(&target_node) {
                        activity_sectors.push(target_node);
                    }
                }
            }
            a_entry = next;
        }

        // Sound/music transition events (`list@0x54`): entries `[ptr from_sector_spo, u32 event_id, ptr next]`.
        let mut sound_transitions = Vec::new();
        let mut s_entry = sound_trans_list.head;
        for _ in 0..sound_trans_list.count.min(256) {
            let Some(e) = s_entry else { break };
            let mut ec = mem.cursor(e);
            let Ok(from_spo) = ec.ptr() else { break };
            let Ok(event_id) = ec.u32() else { break };
            let Ok(next) = ec.ptr() else { break };
            if event_id != 0 && event_id != u32::MAX {
                let from_node = from_spo.and_then(|spo| by_spo.get(&spo).copied());
                if from_spo.is_none() || from_node.is_some() {
                    sound_transitions.push((from_node, event_id));
                }
            }
            s_entry = next;
        }

        Ok(Sector { node, lights, graphic_sectors, collision_sectors, activity_sectors, sound_transitions, border, priority, is_virtual })
    }

    /// Every sector in the scene graph.
    pub fn read_all(mem: &Memory, scene: &Scene) -> Result<Vec<Sector>> {
        let mut by_spo = HashMap::new();
        for (id, node) in scene.nodes.iter().enumerate() {
            if node.kind == NodeKind::Sector {
                by_spo.insert(node.at, id);
            }
        }
        let mut out = Vec::new();
        for (id, node) in scene.nodes.iter().enumerate() {
            if node.kind == NodeKind::Sector {
                if let Some(data) = node.data {
                    out.push(Sector::read_with_map(mem, id, data, &by_spo)?);
                }
            }
        }
        Ok(out)
    }

    /// Volume of this sector's bounding box (used to break equal-priority ties).
    pub fn volume(&self) -> f32 {
        (self.border.1[0] - self.border.0[0]).max(0.0)
            * (self.border.1[1] - self.border.0[1]).max(0.0)
            * (self.border.1[2] - self.border.0[2]).max(0.0)
    }

    pub fn contains(&self, p: [f32; 3]) -> bool {
        (0..3).all(|k| self.border.0[k] <= p[k] && p[k] <= self.border.1[k])
    }

    /// The sector's fog, if it has one switched on.
    pub fn fog(&self) -> Option<&Light> {
        self.lights.iter().find(|l| l.kind == LightKind::Fog && l.on)
    }
}
