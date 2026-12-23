//! The scene graph: a tree of nodes ("super objects"). Each node has a type,
//! a pointer to its data (a character, a sector, a piece of static geometry),
//! a transformation and children.
//!
//! Node layout (0x3C bytes):
//!
//! ```text
//! 0x00 u32  type: 1 world, 2 character, 4 sector, 8 physical object,
//!           0x20 / 0x40 static geometry (IPO), 0x400 geometric object,
//!           0x80000 shadow
//! 0x04 ptr  data
//! 0x08      children: ptr first, ptr last, u32 count
//! 0x14 ptr  next sibling, 0x18 ptr previous sibling, 0x1C ptr parent
//! 0x20 ptr  transformation, 0x24 ptr static transformation
//! 0x28 i32  global matrix
//! 0x2C u32  draw flags (stored inverted), 0x30 u32 flags, 0x34 u32
//! 0x38 ptr  bounding volume
//! ```
//!
//! A character (perso) starts with pointers to its parts:
//!
//! ```text
//! 0x00 ptr 3D data, 0x04 ptr standard game info, 0x08 ptr dynamics,
//! 0x0C ptr brain (AI), 0x10 ptr camera, 0x14 ptr collision set,
//! 0x18 ptr way, 0x1C ptr light, 0x20 ptr sector info, 2 × u32
//! ```
//!
//! Its standard game info starts with three indices into the object type
//! name tables (family, model, instance) and a pointer back to its node:
//!
//! ```text
//! 0x00 3 × u32 family, model, instance; 0x0C ptr node; 0x10 4 × u32
//! 0x20 u32 custom bits, 0x24 u32 AI custom bits, 0x28 u8 platform type,
//! 0x29 u8 flags (0x40 always active), 0x2A u8, u8 transparency zone,
//! 0x2C u32 initial custom bits, 0x30 u32 initial AI custom bits,
//! 0x34 u8 hit points, 0x35 u8 hit points max, 0x36 u8,
//! 0x37 u8 too-far limit
//! ```
//!
//! Up to 0x34 as raymap reads it. The hit points are 40 of 40 for Rayman
//! and the global character (whose scripts refill them to 40), 3 of 3 for
//! most others; the too-far limit is 5 for the health lums, whose scripts
//! set 5 again, 70 for most characters and 100 for Rayman.
//!
//! Static geometry (IPO) data: `ptr physical object, ptr radiosity, u32,
//! ptr portal camera, 3 × u32, 0x32 name`.

use std::collections::HashMap;

use super::memory::{Cursor, Memory, Ptr, Transform};
use super::ObjectTypes;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    World,
    Character,
    Sector,
    PhysicalObject,
    /// Static geometry ("instantiated physical object").
    Ipo,
    /// Static geometry with type 0x40.
    Ipo2,
    GeometricObject,
    Shadow,
    Unknown(u32),
}

impl NodeKind {
    pub(crate) fn from_code(code: u32) -> NodeKind {
        match code {
            0x1 => NodeKind::World,
            0x2 => NodeKind::Character,
            0x4 => NodeKind::Sector,
            0x8 => NodeKind::PhysicalObject,
            0x20 => NodeKind::Ipo,
            0x40 => NodeKind::Ipo2,
            0x400 => NodeKind::GeometricObject,
            0x80000 => NodeKind::Shadow,
            other => NodeKind::Unknown(other),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            NodeKind::World => "World",
            NodeKind::Character => "Character",
            NodeKind::Sector => "Sector",
            NodeKind::PhysicalObject => "Physical object",
            NodeKind::Ipo | NodeKind::Ipo2 => "Static geometry",
            NodeKind::GeometricObject => "Geometric object",
            NodeKind::Shadow => "Shadow",
            NodeKind::Unknown(_) => "Unknown",
        }
    }
}

/// A character's names from the object type tables.
#[derive(Debug, Clone, Default)]
pub struct CharacterInfo {
    pub family: Option<String>,
    pub model: Option<String>,
    pub instance: Option<String>,
    /// Index into the family name table (the families list uses it too).
    pub family_index: u32,
    pub brain: Option<Ptr>,
    pub data_3d: Option<Ptr>,
    pub dynamics: Option<Ptr>,
    pub collision: Option<Ptr>,
    /// The custom bits it starts with (and gets back when it starts
    /// again), the first 32 in the low half: scripts number them from 1.
    pub custom_bits: u64,
    /// 0x40: always active, wherever the main character is.
    pub flags: u8,
    /// Hit points now (0x1d), the maximum now (0x1e), the highest the
    /// maximum goes (0x1f), and what the first two start as (0x34, 0x35).
    pub hit_points: u8,
    pub hit_points_max: u8,
    pub hit_points_limit: u8,
    pub hit_points_init: u8,
    pub hit_points_max_init: u8,
    /// `StdGame+0x11`: death/respawn init mode (`1` = re-initialize in place on
    /// `KillPerso` per `Rayman3.exe` `0x448f90`, `2` = remove/deactivate).
    pub init_type: u8,
    /// Its mind only runs within this distance of the main character.
    pub too_far: u8,
}

pub type NodeId = usize;

#[derive(Debug, Clone)]
pub struct Node {
    pub at: Ptr,
    pub kind: NodeKind,
    pub data: Option<Ptr>,
    pub transform: Option<Transform>,
    pub flags: u32,
    pub draw_flags: u32,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    /// For characters.
    pub character: Option<CharacterInfo>,
    /// For static geometry: its name.
    pub name: Option<String>,
}

impl Node {
    /// A short name for lists: the character's instance or model name, the
    /// geometry's name, or the type.
    pub fn title(&self) -> String {
        if let Some(c) = &self.character {
            if let Some(n) = c.instance.as_ref().or(c.model.as_ref()).or(c.family.as_ref()) {
                return n.clone();
            }
        }
        if let Some(n) = self.name.as_ref().filter(|n| !n.is_empty()) {
            return n.clone();
        }
        self.kind.label().to_string()
    }

    pub fn is_hidden(&self) -> bool {
        self.flags & 0b10 != 0
    }
}

/// The roots the level header names.
#[derive(Debug, Clone, Copy, Default)]
pub struct Roots {
    pub actual_world: Option<NodeId>,
    pub dynamic_world: Option<NodeId>,
    pub inactive_dynamic_world: Option<NodeId>,
    pub transit_dynamic_world: Option<NodeId>,
    pub father_sector: Option<NodeId>,
}

#[derive(Debug, Clone, Default)]
pub struct Scene {
    pub nodes: Vec<Node>,
    pub roots: Roots,
}

impl Scene {
    pub fn count(&self, kind: NodeKind) -> usize {
        self.nodes.iter().filter(|n| n.kind == kind).count()
    }

    /// Nodes under `id`, depth first, `id` included.
    pub fn descendants(&self, id: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack = vec![id];
        while let Some(n) = stack.pop() {
            out.push(n);
            stack.extend(self.nodes[n].children.iter().rev());
        }
        out
    }
}

pub(super) struct SceneReader<'a> {
    mem: &'a Memory,
    types: &'a ObjectTypes,
    scene: Scene,
    by_ptr: HashMap<Ptr, NodeId>,
}

/// Deeper than any real hierarchy; stops a corrupt one from recursing forever.
const MAX_DEPTH: usize = 64;

impl<'a> SceneReader<'a> {
    pub fn new(mem: &'a Memory, types: &'a ObjectTypes) -> Self {
        Self { mem, types, scene: Scene::default(), by_ptr: HashMap::new() }
    }

    pub fn finish(self) -> Scene {
        self.scene
    }

    pub fn root(&mut self, at: Option<Ptr>) -> Result<Option<NodeId>> {
        at.map(|p| self.node(p, None, 0)).transpose()
    }

    pub fn set_roots(&mut self, roots: Roots) {
        self.scene.roots = roots;
    }

    fn node(&mut self, at: Ptr, parent: Option<NodeId>, depth: usize) -> Result<NodeId> {
        if let Some(&id) = self.by_ptr.get(&at) {
            // read earlier as a root; now it has its parent
            if self.scene.nodes[id].parent.is_none() && parent != Some(id) {
                self.scene.nodes[id].parent = parent;
            }
            return Ok(id);
        }
        if depth > MAX_DEPTH {
            return Err(Error::Format(format!("at {at}: scene graph deeper than {MAX_DEPTH}")));
        }
        let mut c = self.mem.cursor(at);
        let kind = NodeKind::from_code(c.u32()?);
        let data = c.ptr()?;
        let children = c.list()?;
        let _next = c.ptr()?;
        let _prev = c.ptr()?;
        let _parent = c.ptr()?;
        let matrix = c.ptr()?;
        let _static_matrix = c.ptr()?;
        c.i32()?;
        let draw_flags = !c.u32()?;
        let flags = c.u32()?;
        c.u32()?;
        let _bounding_volume = c.ptr()?;

        let transform = matrix.map(|m| self.mem.cursor(m).matrix()).transpose()?;
        let character = match (kind, data) {
            (NodeKind::Character, Some(d)) => Some(self.character(d)?),
            _ => None,
        };
        let name = match (kind, data) {
            (NodeKind::Ipo | NodeKind::Ipo2, Some(d)) => Some(ipo_name(&mut self.mem.cursor(d))?),
            _ => None,
        };

        let id = self.scene.nodes.len();
        self.scene.nodes.push(Node { at, kind, data, transform, flags, draw_flags, parent, children: Vec::new(), character, name });
        self.by_ptr.insert(at, id);

        // children are linked through their sibling pointers (offset 0x14)
        let mut next = children.head;
        for _ in 0..children.count {
            let Some(child_at) = next else { break };
            let child = self.node(child_at, Some(id), depth + 1)?;
            if !self.scene.nodes[id].children.contains(&child) {
                self.scene.nodes[id].children.push(child);
            }
            next = self.mem.cursor(child_at.add(0x14)).ptr()?;
        }
        Ok(id)
    }

    /// A character of the always pool: a node of its own, outside the
    /// hierarchy, whose `at` is the character itself (it has no super object).
    pub fn template(&mut self, character: Ptr) -> Result<NodeId> {
        if let Some(&id) = self.by_ptr.get(&character) {
            return Ok(id);
        }
        let info = self.character(character)?;
        let id = self.scene.nodes.len();
        self.scene.nodes.push(Node {
            at: character,
            kind: NodeKind::Character,
            data: Some(character),
            transform: None,
            flags: 0,
            draw_flags: !0,
            parent: None,
            children: Vec::new(),
            character: Some(info),
            name: None,
        });
        self.by_ptr.insert(character, id);
        Ok(id)
    }

    fn character(&self, at: Ptr) -> Result<CharacterInfo> {
        let mut c = self.mem.cursor(at);
        let data_3d = c.ptr()?;
        let std_game = c.ptr()?;
        let dynamics = c.ptr()?;
        let brain = c.ptr()?;
        let _camera = c.ptr()?;
        let collision = c.ptr()?;
        let mut info = CharacterInfo { brain, data_3d, dynamics, collision, ..Default::default() };
        if let Some(sg) = std_game {
            let mut s = self.mem.cursor(sg);
            let (family, model, instance) = (s.u32()?, s.u32()?, s.u32()?);
            info.family_index = family;
            info.family = self.types.name(0, family);
            info.model = self.types.name(1, model);
            info.instance = self.types.name(2, instance);
            // 0x0c..0x10: u32, 0x10: u8, 0x11: u8 init_type (1 = reinit on KillPerso, 2 = remove)
            s.skip(5)?;
            info.init_type = s.u8()?;
            s.skip(11)?;
            info.hit_points = s.u8()?;
            info.hit_points_max = s.u8()?;
            info.hit_points_limit = s.u8()?;
            // 0x20, 0x24: the custom bits now; 0x2c, 0x30: what they start
            // as (a character started again gets them back, 0x46337c)
            s.skip(8)?;
            s.u8()?;
            info.flags = s.u8()?;
            s.skip(2)?;
            info.custom_bits = s.u32()? as u64 | (s.u32()? as u64) << 32;
            info.hit_points_init = s.u8()?;
            info.hit_points_max_init = s.u8()?;
            s.u8()?;
            info.too_far = s.u8()?;
        }
        Ok(info)
    }
}

fn ipo_name(c: &mut Cursor) -> Result<String> {
    c.ptr()?; // physical object
    c.ptr()?; // radiosity
    c.u32()?;
    c.ptr()?; // portal camera
    c.skip(12)?;
    c.fixed_str(0x32)
}
