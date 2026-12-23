//! Levels: the `.lvl`/`.ptr` files, read into a relocated memory image
//! ([`memory`]), the fix header ([`fix`]), the level header, the scene
//! graph ([`scene`]) and the static geometry ([`geometry`]).
//!
//! A level is loaded together with the fix (`Gamedatabin/fix.lvl`, always
//! loaded) and, for most levels, a transit file (`<level>/transit.lvl`, the
//! part of the previous level that is carried over).
//!
//! Level header layout (Rayman 3 PC; memory offsets from 0 in the level file):
//!
//! ```text
//! u32, 4 × u32, 0x18 timestamp text, 7 × u32
//! 0x104 loading screen name, u32
//! u32 fix texture count n; (1024 − n) × ptr texture; (1024 − n) × u32 memory channel
//! without transit: ptr lightmap texture, ptr overlight texture
//! ptr actual world, ptr dynamic world, u32, ptr inactive dynamic world,
//! ptr father sector, ptr first submap position, u32 always count,
//! list spawnable characters, 3 × ptr always-reusable blocks
//! 3 × object type name lists (family, model, instance): ptr first, ptr last, u32 count
//! ptr light, ptr character launching sound events, 2 × ptr collision geometry
//! without transit: u32
//! list ?, list families, list always active characters (entries `ptr next,
//! ptr previous, ptr header, ptr character, u32`)
//! without transit: list main characters
//! 4 × u32, ptr cinematics manager, u8, u8 IPO RLI table count, u16
//! ptr tagged faces table, u32 count, 2 × ptr collision geometry
//! u32, u32 count, u32, ptr table
//! ptr internal structure first, ptr last
//! without transit: u32 count, 3 × ptr geometry arrays
//! u32 visual material count, ptr visual materials
//! ptr dynamic node list
//! u32 n, n × (ptr fix character node, 0x54 transformation, u32, u32)
//! ptr animation bank
//! ```
//!
//! With a transit file, its block at offset 0x10 overrides the world
//! pointers: ptr lightmap, ptr overlight, ptr transit dynamic world,
//! ptr actual world, ptr dynamic world, ptr inactive dynamic world.
//!
//! A list is `ptr first, ptr last, u32 count`. Object type names are nodes of
//! `ptr next, ptr previous, ptr header, ptr name, u8, u8 id, u16`.
//!
//! The always pool: the spawnable characters are a list of `ptr next, ptr
//! previous, ptr header, u32 number, ptr character`; the first always block
//! holds `always count` reusable super objects of 0x80 bytes, each of type
//! character with character data of its own (measured: the pointer fields
//! repeat every 0x80 bytes in every level).

pub mod ai;
pub mod ai_names;
pub mod ai_text;
pub mod anim;
pub mod character;
pub mod cine;
pub mod collision;
pub mod fix;
pub mod geometry;
pub mod graph;
pub mod input;
pub mod memory;
pub mod scene;
pub mod sector;

use std::path::Path;

use fix::Fix;
use memory::{Cursor, FileId, ListHeader, Memory, Ptr, Transform};
use scene::{NodeId, NodeKind, Roots, Scene, SceneReader};

use crate::Result;

/// A texture as a level refers to it: its file name in the texture archives
/// and how it is used.
#[derive(Debug, Clone)]
pub struct TextureInfo {
    pub at: Ptr,
    /// Path in the texture archives, with the original `.tga` extension and
    /// backslashes (`ROCHE\\ro_base.tga`).
    pub name: String,
    pub flags: u32,
    pub width: u16,
    pub height: u16,
    pub mipmaps: u32,
    /// Tiling and mirroring.
    pub flags_byte: u8,
}

impl TextureInfo {
    /// Layout: `u32, u16, u16, ptr buffer, u32, u32, u32 flags, u16 height,
    /// u16 width, u16 height, u16 width, 4 × u32, u32, u32 mipmaps, 4 × u32,
    /// u8, u8 flags, name text`.
    pub fn read(mem: &Memory, at: Ptr) -> Result<TextureInfo> {
        let mut c = mem.cursor(at);
        c.skip(8)?;
        c.skip(4)?; // runtime buffer
        c.skip(8)?;
        let flags = c.u32()?;
        c.skip(4)?;
        let height = c.u16()?;
        let width = c.u16()?;
        c.skip(20)?;
        let mipmaps = c.u32()?;
        c.skip(16)?;
        c.u8()?;
        let flags_byte = c.u8()?;
        let name = c.c_str()?;
        Ok(TextureInfo { at, name, flags, width, height, mipmaps, flags_byte })
    }

    /// The texture's path in the archives (`roche/ro_base.gf`), as
    /// [`crate::cnt::CntEntry::path`] has it, for a case-insensitive match.
    pub fn archive_path(&self) -> String {
        let p = self.name.replace('\\', "/");
        match p.rsplit_once('.') {
            Some((stem, _)) => format!("{stem}.gf"),
            None => format!("{p}.gf"),
        }
    }
}

/// An entry of the object type name tables.
#[derive(Debug, Clone)]
pub struct ObjectType {
    pub name: String,
    pub id: u8,
}

/// The three object type name tables: families, models and instances.
#[derive(Debug, Clone, Default)]
pub struct ObjectTypes {
    pub tables: [Vec<ObjectType>; 3],
}

impl ObjectTypes {
    pub fn name(&self, table: usize, index: u32) -> Option<String> {
        self.tables[table].get(index as usize).map(|t| t.name.clone())
    }

    pub fn families(&self) -> &[ObjectType] {
        &self.tables[0]
    }
}

/// A family: the shared definition of a kind of character (states,
/// animations, the objects it can show).
///
/// Layout: `ptr next, ptr previous, ptr header, u32 index, list states,
/// list preloaded animations, ptr default objects, list object lists,
/// ptr bounding volume, ptr vectors, u32 count, u32, u32, u8, u8,
/// u8 animation bank, u8 properties`.
#[derive(Debug, Clone)]
pub struct Family {
    pub at: Ptr,
    pub index: u32,
    pub name: Option<String>,
    pub states: u32,
    pub object_lists: u32,
    pub animation_bank: u8,
    pub properties: u8,
}

impl Family {
    fn read(c: &mut Cursor, types: &ObjectTypes) -> Result<(Family, Option<Ptr>)> {
        let at = c.pos();
        let next = c.ptr()?;
        c.ptr()?;
        c.ptr()?;
        let index = c.u32()?;
        let states = c.list()?.count;
        c.list()?; // preloaded animations
        c.ptr()?;
        let object_lists = c.list()?.count;
        c.ptr()?;
        c.ptr()?;
        c.skip(4 + 4 + 4 + 2)?;
        let animation_bank = c.u8()?;
        let properties = c.u8()?;
        let name = types.name(0, index);
        Ok((Family { at, index, name, states, object_lists, animation_bank, properties }, next))
    }
}

/// What the level header holds, apart from the scene graph.
#[derive(Debug, Clone)]
pub struct LevelHeader {
    pub timestamp: String,
    /// The loading screen shown for this level.
    pub loading_screen: String,
    /// Texture slots after the fix's (up to 1024 in all).
    pub textures: Vec<Option<TextureInfo>>,
    pub lightmap: Option<TextureInfo>,
    pub overlight: Option<TextureInfo>,
    pub spawnable: ListHeader,
    pub always_count: u32,
    /// Where the always pool's reusable blocks start: `always_count` empty
    /// super objects, then two blocks raymap doesn't name.
    pub always_blocks: [Option<Ptr>; 3],
    /// The characters whose minds run wherever the main character is
    /// (Rayman, the camera, the global managers, some lums).
    pub always_active: Vec<Ptr>,
    pub visual_materials: u32,
    pub cinematics: Option<Ptr>,
    /// Initial music / ambiance DARE sound event fired on level start (offset before sound relocation table).
    pub initial_sound_event: Option<u32>,
    /// Where the fix's characters stand in this level.
    pub fix_character_placements: Vec<(Ptr, Transform)>,
    pub animation_bank: Option<Ptr>,
}

/// The always pool: characters a level keeps ready for scripts to generate
/// (`GenerateObject`) instead of placing them, such as the copy of a lum that
/// flies to Rayman. An instance takes one of the slots while it exists.
#[derive(Debug, Clone, Default)]
pub struct Always {
    /// The templates: their number in the pool and their scene node, a node
    /// of its own outside the scene's hierarchy.
    pub templates: Vec<(u32, NodeId)>,
    /// The character data of each slot, which an instance in it takes as its own.
    pub slots: Vec<Ptr>,
}

/// Bytes between the always pool's reusable super objects.
const ALWAYS_SLOT_SIZE: u32 = 0x80;

/// A loaded level.
pub struct Level {
    pub name: String,
    pub memory: Memory,
    pub fix: Fix,
    pub header: LevelHeader,
    pub object_types: ObjectTypes,
    pub families: Vec<Family>,
    pub scene: Scene,
    pub always: Always,
}

impl Level {
    /// Loads a level (a folder name inside the data folder, e.g. `wood_10`).
    pub fn load(data_dir: &Path, name: &str) -> Result<Level> {
        let memory = Memory::load(data_dir, Some(name))?;
        let fix = Fix::read(&memory)?;
        let has_transit = memory.has(FileId::Transit);
        let mut c = memory.cursor(Ptr::new(FileId::Lvl, 0));

        c.skip(4 + 16)?;
        let timestamp = c.fixed_str(0x18)?.trim_end().to_string();
        c.skip(7 * 4)?;
        let loading_screen = c.fixed_str(0x104)?;
        c.u32()?;

        let num_fix_textures = c.u32()?;
        if num_fix_textures as usize != fix.textures.len() {
            return Err(crate::Error::Format(format!(
                "{name}: the level counts {num_fix_textures} fix textures, the fix has {}",
                fix.textures.len()
            )));
        }
        let slots = 1024usize.saturating_sub(num_fix_textures as usize);
        let texture_ptrs = (0..slots).map(|_| c.ptr()).collect::<Result<Vec<_>>>()?;
        c.skip(slots * 4)?;
        let textures = texture_ptrs.into_iter().map(|p| p.map(|p| TextureInfo::read(&memory, p)).transpose()).collect::<Result<Vec<_>>>()?;
        let read_texture = |p: Option<Ptr>| p.map(|p| TextureInfo::read(&memory, p)).transpose();
        let (mut lightmap, mut overlight) = (None, None);
        if !has_transit {
            lightmap = read_texture(c.ptr()?)?;
            overlight = read_texture(c.ptr()?)?;
        }

        let mut actual_world = c.ptr()?;
        let mut dynamic_world = c.ptr()?;
        c.u32()?;
        let mut inactive_dynamic_world = c.ptr()?;
        let father_sector = c.ptr()?;
        let _first_submap_position = c.ptr()?;
        let always_count = c.u32()?;
        let spawnable = c.list()?;
        let always_blocks = [c.ptr()?, c.ptr()?, c.ptr()?];

        let mut object_types = ObjectTypes::default();
        for table in &mut object_types.tables {
            let list = c.list()?;
            *table = read_object_types(&memory, list)?;
        }

        c.ptr()?; // light
        c.ptr()?; // character launching sound events
        c.ptr()?;
        c.ptr()?; // collision geometry
        if !has_transit {
            c.u32()?;
        }
        c.list()?;
        let families_list = c.list()?;
        let always_active_list = c.list()?;
        if !has_transit {
            c.list()?; // main characters
        }
        c.skip(16)?;
        let cinematics = c.ptr()?;
        c.skip(4)?;
        c.ptr()?; // tagged faces
        c.u32()?;
        c.ptr()?;
        c.ptr()?;
        let raw_initial_sound = c.u32()?;
        let initial_sound_event = (raw_initial_sound != 0 && raw_initial_sound != u32::MAX).then_some(raw_initial_sound);
        c.u32()?;
        c.u32()?;
        c.ptr()?;
        c.ptr()?; // internal structure
        c.ptr()?;
        if !has_transit {
            c.u32()?;
            for _ in 0..3 {
                c.ptr()?;
            }
        }
        let visual_materials = c.u32()?;
        c.ptr()?;
        c.ptr()?; // dynamic node list

        let placements = c.u32()?;
        let mut fix_character_placements = Vec::with_capacity(placements as usize);
        for _ in 0..placements {
            let node = c.ptr_some("fix character node")?;
            let transform = c.matrix()?;
            c.skip(8)?;
            fix_character_placements.push((node, transform));
        }
        let animation_bank = c.ptr()?;

        let mut transit_dynamic_world = None;
        if has_transit {
            let mut t = memory.cursor(Ptr::new(FileId::Transit, 0x10));
            lightmap = read_texture(t.ptr()?)?;
            overlight = read_texture(t.ptr()?)?;
            transit_dynamic_world = t.ptr()?;
            actual_world = t.ptr()?;
            dynamic_world = t.ptr()?;
            inactive_dynamic_world = t.ptr()?;
        }

        let families = read_families(&memory, families_list, &object_types)?;
        let always_active = read_always_active(&memory, always_active_list)?;

        let mut reader = SceneReader::new(&memory, &object_types);
        let roots = Roots {
            dynamic_world: reader.root(dynamic_world)?,
            inactive_dynamic_world: reader.root(inactive_dynamic_world)?,
            transit_dynamic_world: reader.root(transit_dynamic_world)?,
            father_sector: reader.root(father_sector)?,
            actual_world: reader.root(actual_world)?,
        };
        reader.set_roots(roots);
        let mut always = Always { slots: read_always_slots(&memory, always_blocks[0], always_count)?, ..Always::default() };
        for (number, character) in read_spawnable(&memory, spawnable)? {
            always.templates.push((number, reader.template(character)?));
        }
        let scene = reader.finish();

        let header = LevelHeader {
            timestamp,
            loading_screen,
            textures,
            lightmap,
            overlight,
            spawnable,
            always_count,
            always_blocks,
            always_active,
            visual_materials,
            cinematics,
            initial_sound_event,
            fix_character_placements,
            animation_bank,
        };
        Ok(Level { name: name.to_string(), memory, fix, header, object_types, families, scene, always })
    }

    /// The textures this level can use: the fix's, then its own.
    pub fn textures(&self) -> impl Iterator<Item = &TextureInfo> {
        self.fix.textures.iter().chain(&self.header.textures).flatten()
    }
}

/// The level list, from the fix (in the game's order).
pub fn level_names(data_dir: &Path) -> Result<Vec<String>> {
    let memory = Memory::load(data_dir, None)?;
    Ok(Fix::read(&memory)?.levels)
}

fn read_object_types(mem: &Memory, list: ListHeader) -> Result<Vec<ObjectType>> {
    let mut out = Vec::with_capacity(list.count as usize);
    let mut next = list.head;
    for _ in 0..list.count {
        let Some(at) = next else { break };
        let mut c = mem.cursor(at);
        next = c.ptr()?;
        c.ptr()?;
        c.ptr()?;
        let name_at = c.ptr_some("object type name")?;
        c.u8()?;
        let id = c.u8()?;
        let name = mem.cursor(name_at).c_str()?;
        out.push(ObjectType { name, id });
    }
    Ok(out)
}

/// The always active characters: entries of `ptr next, ptr previous, ptr
/// header, ptr character, u32`.
fn read_always_active(mem: &Memory, list: ListHeader) -> Result<Vec<Ptr>> {
    let mut out = Vec::with_capacity(list.count as usize);
    let mut next = list.head;
    for _ in 0..list.count {
        let Some(at) = next else { break };
        let mut c = mem.cursor(at);
        next = c.ptr()?;
        c.ptr()?;
        c.ptr()?;
        out.push(c.ptr_some("always active character")?);
    }
    Ok(out)
}

/// The spawnable characters: (number in the pool, character).
fn read_spawnable(mem: &Memory, list: ListHeader) -> Result<Vec<(u32, Ptr)>> {
    let mut out = Vec::with_capacity(list.count as usize);
    let mut next = list.head;
    for _ in 0..list.count {
        let Some(at) = next else { break };
        let mut c = mem.cursor(at);
        next = c.ptr()?;
        c.ptr()?;
        c.ptr()?; // the list
        let number = c.u32()?;
        out.push((number, c.ptr_some("spawnable character")?));
    }
    Ok(out)
}

/// The character data of each of the always pool's reusable super objects.
fn read_always_slots(mem: &Memory, first: Option<Ptr>, count: u32) -> Result<Vec<Ptr>> {
    let Some(first) = first else { return Ok(Vec::new()) };
    (0..count)
        .map(|i| {
            let at = first.add(i * ALWAYS_SLOT_SIZE);
            let mut c = mem.cursor(at);
            match NodeKind::from_code(c.u32()?) {
                NodeKind::Character => c.ptr_some("always slot character"),
                other => Err(crate::Error::Format(format!("always slot at {at} is a {}, not a character", other.label()))),
            }
        })
        .collect()
}

fn read_families(mem: &Memory, list: ListHeader, types: &ObjectTypes) -> Result<Vec<Family>> {
    let mut out = Vec::with_capacity(list.count as usize);
    let mut next = list.head;
    for _ in 0..list.count {
        let Some(at) = next else { break };
        let (family, n) = Family::read(&mut mem.cursor(at), types)?;
        out.push(family);
        next = n;
    }
    Ok(out)
}
