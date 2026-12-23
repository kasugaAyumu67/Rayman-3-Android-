//! Characters (persos): what they look like and how they move.
//!
//! ```text
//! 3D data:            ptr initial state, ptr current state, ptr state,
//!                     ptr current object list, ptr initial object list,
//!                     ptr family
//! family:             ptr next, ptr previous, ptr header, u32 index,
//! (see `Family`)      0x10 list states, 0x1C list sub-animations, 0x28 ptr
//!                     default object list, 0x2C list object lists, ...,
//!                     0x4E u8 animation bank
//! sub-animation:      ptr next, ptr animation reference
//! state (0x34):       ptr next in family, ptr animation reference,
//!                     list transitions, list prohibited states,
//!                     0x20 ptr next state (automatic), 0x24 ptr mechanics, ptr, ptr,
//!                     u8 custom bits, 0x31 u8 speed (frames a second), u8, u8
//! transition (0x10):  ptr next, ptr target state, ptr state to go through,
//!                     u8 linking, u8, u8, u8
//! prohibited state:   ptr next, ptr state
//! mechanics:          u32 type, u32 flags, f32 gravity, f32 maximum rebound, u32,
//!                     f32 slope limit, 3 × f32 inertia (x, y, z up), f32 tilt
//!                     intensity, inertia, origin, 3 × f32 maximum inertia
//! animation ref:      u16 frames, u8 speed, u8 channels, ptr events,
//!                     ptr morph data, 0x0C u16 animation (in the family's
//!                     bank), u8 events, u8
//! event (12):         ptr what happens, u16 id, u16 frame, u16 channel, u16
//! what happens:       u32 code, u32 kind (0 a sound, 3 a user event: user
//!                     event `code − 6`, which scripts ask with `UserEvent_IsSet`)
//! object list:        ptr next, ptr entries, ptr, u16 entry count, u16
//! object list entry:  ptr scale (3 × f32), ptr physical object, u32 a,
//! (0x14)              u16, u16, u32 b; the physical object is valid when
//!                     a or b is non-zero
//! ```
//!
//! A physical object leads to its meshes as for static geometry (visual set,
//! most detailed LOD). A visual set of kind 1 is a *patch*, a morph target:
//! ptr base mesh, u32 count, ptr vertices; each vertex u16 index, u16, and
//! 3 × f32 position (the base mesh's vertex moves there when morphed fully). Fix characters (Rayman) are placed by the level
//! header's placement list instead of their scene node.

use std::collections::HashMap;

use super::anim::AnimBank;
use super::geometry::{Mat4, Material, Mesh};
use super::memory::{Memory, Ptr};
use super::scene::{NodeId, NodeKind};
use super::Level;
use crate::{Error, Result};

/// What the physics does with a character in a state (the game's *mechanics
/// ID card*). Vectors are in game axes (x, y, z up).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mechanics {
    pub kind: u32,
    pub flags: u32,
    /// Downward acceleration.
    pub gravity: f32,
    pub max_rebound: f32,
    /// Steepest slope that can be stood on (a cosine, 0 for none).
    pub slope_limit: f32,
    /// How quickly speed along each axis decays (1 keeps it).
    pub inertia: [f32; 3],
    pub tilt_intensity: f32,
    pub tilt_inertia: f32,
    pub tilt_origin: f32,
    pub max_inertia: [f32; 3],
}

/// Something an animation does at one of its frames: play a sound, tell
/// the scripts (a *user event*), throw particles…
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimEvent {
    pub frame: u16,
    /// The channel (bone) where it happens.
    pub channel: i16,
    pub id: u16,
    /// What happens: `kind` 0 is a sound, 3 a user event.
    pub what: Option<Ptr>,
    pub kind: u32,
    pub code: u32,
}

impl AnimEvent {
    /// The number scripts ask with `UserEvent_IsSet(n)`. Every family of
    /// the game whose scripts ask for one has its events this way.
    pub fn user_event(&self) -> Option<u8> {
        (self.kind == 3 && (6..6 + 32).contains(&self.code)).then(|| (self.code - 6) as u8)
    }

    /// The DARE sound event ID (`CEventResData` `uuid_id`) triggered by this
    /// animation event (`kind` byte 0 == `0`).
    ///
    /// `kind` (`w1`) packs 4 flag bytes:
    /// - byte 0 (`kind & 0xFF`): event type (`0` = Sound, `3` = UserEvent)
    /// - byte 1 (`(kind >> 8) & 0xFF`): sub-type (`0x00` = SFX, `0x02` = vocal grunt)
    /// - byte 2 (`(kind >> 16) & 0xFF`): `0xFF` = fire on **state exit** (`Stop_*`)
    /// - byte 3 (`(kind >> 24) & 0xFF`): `0xFF` = fire once on **state enter** (loops),
    ///   `0x00` = every cycle at `frame`, `1..=254` = every `N` cycles at `frame`.
    pub fn sound_event(&self) -> Option<u32> {
        ((self.kind & 0xFF) == 0 && self.code != 0 && self.code != u32::MAX).then_some(self.code)
    }

    /// True when this sound event fires on exiting the state (`Stop_RSb_Helico01`, etc.).
    pub fn is_on_exit(&self) -> bool {
        ((self.kind >> 16) & 0xFF) == 0xFF
    }

    /// True when this sound event fires once on entering the state (`Play_RSb_Helico01`, etc.).
    pub fn is_on_enter(&self) -> bool {
        ((self.kind >> 24) & 0xFF) == 0xFF
    }

    /// Cycle repeat interval (`0` = every cycle; `N > 1` = every `N` cycles).
    pub fn repeat_interval(&self) -> u32 {
        let b = (self.kind >> 24) & 0xFF;
        if b == 0 || b == 0xFF { 0 } else { b }
    }
}

#[derive(Debug, Clone)]
pub struct State {
    pub at: Ptr,
    /// Its place in the family's list (which zones it switches on, see
    /// [`CollSet`](super::collision::CollSet)).
    pub index: u16,
    /// Changing to it leaves the zones as they are (its animation
    /// reference's byte 0x0F is 1; 0x45bb10).
    pub keeps_zones: bool,
    /// Animation in the family's bank.
    pub animation: Option<u16>,
    /// Frames a second.
    pub speed: u8,
    /// The state that follows when the animation ends.
    pub next: Option<Ptr>,
    /// What scripts ask of the state with `IsCurrentStateCustomBitSet`.
    pub custom_bits: u8,
    pub mechanics: Option<Mechanics>,
    /// What the animation does at its frames.
    pub events: Vec<AnimEvent>,
    /// States that are reached from this one through another.
    pub transitions: Vec<Transition>,
    /// States this one can't change to unless forced.
    pub prohibited: Vec<Ptr>,
}

/// A way from one state to another through a third: asked for `target`,
/// the character plays `via` first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    pub target: Ptr,
    pub via: Ptr,
    pub linking: u8,
}

/// An animation a character plays over its state's on some of its channels
/// (the family's *sub-animations*): Rayman's fists winding up, charging and
/// throwing while he stands, walks or jumps. Scripts name one by its place
/// in the family's list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubAnimation {
    /// Animation in the family's bank.
    pub animation: u16,
    pub frames: u16,
    /// Frames a second.
    pub speed: u8,
    /// Frame events (user events and animation sounds) fired as the
    /// sub-animation plays.
    pub events: Vec<AnimEvent>,
}

#[derive(Debug, Clone, Copy)]
pub struct ObjectEntry {
    pub scale: [f32; 3],
    /// The mesh (most detailed LOD) of the entry's physical object.
    pub mesh: Ptr,
}

/// A morph target: positions that some vertices of a base mesh take on.
#[derive(Debug, Clone)]
pub struct MorphTarget {
    /// The mesh it applies to.
    pub mesh: Ptr,
    /// Vertex index and its position when fully morphed.
    pub vertices: Vec<(u16, [f32; 3])>,
}

/// An object list (skin/mesh table) belonging to a character's family.
/// Scripts switch between these via `ChangeCurrentObjectTable(ObjectTableRef)`.
#[derive(Debug, Clone, Default)]
pub struct ObjectTable {
    pub objects: Vec<Option<ObjectEntry>>,
    pub morph_targets: HashMap<u16, MorphTarget>,
}

#[derive(Debug, Clone)]
pub struct CharacterModel {
    pub node: NodeId,
    /// World transformation of the character.
    pub transform: Mat4,
    /// Index into [`Characters::banks`].
    pub bank: usize,
    pub state: Option<Ptr>,
    pub states: HashMap<Ptr, State>,
    /// The family's sub-animations, in its order.
    pub sub_animations: Vec<SubAnimation>,
    /// The current object list's entries, by index.
    pub objects: Vec<Option<ObjectEntry>>,
    /// Morph targets in the object list, by entry index (animations morph
    /// towards these).
    pub morph_targets: HashMap<u16, MorphTarget>,
    /// All object tables of the character's family, keyed by `ObjectList` address
    /// (for `ChangeCurrentObjectTable`).
    pub object_tables: HashMap<Ptr, ObjectTable>,
}

#[derive(Debug, Clone, Default)]
pub struct Characters {
    /// Bank 0 is the fix's, 1 to 4 the level's.
    pub banks: Vec<AnimBank>,
    pub characters: Vec<CharacterModel>,
    pub meshes: HashMap<Ptr, Mesh>,
    pub materials: HashMap<Ptr, Material>,
}

/// A pointer field that may hold a non-pointer value (such as −1).
fn loose_ptr(mem: &Memory, at: Ptr) -> Option<Ptr> {
    mem.pointer_at(at)
}

impl Characters {
    pub fn read(level: &Level) -> Result<Characters> {
        let mem = &level.memory;
        let mut out = Characters::default();
        let fix_banks = match level.fix.animation_bank {
            Some(p) => AnimBank::read_banks(mem, p, 1)?,
            None => vec![AnimBank::default()],
        };
        let level_banks = match level.header.animation_bank {
            Some(p) if Some(p) != level.fix.animation_bank => AnimBank::read_banks(mem, p, 4)?,
            _ => vec![fix_banks[0].clone(); 4],
        };
        out.banks = fix_banks.into_iter().chain(level_banks).collect();

        let mut table_cache: HashMap<Ptr, ObjectTable> = HashMap::new();
        for (id, node) in level.scene.nodes.iter().enumerate() {
            if node.kind != NodeKind::Character {
                continue;
            }
            let Some(data_3d) = node.character.as_ref().and_then(|c| c.data_3d) else { continue };
            let mut c = mem.cursor(data_3d);
            c.ptr()?; // initial state
            let state = loose_ptr(mem, c.pos());
            c.skip(4)?;
            c.skip(4)?;
            let object_list = loose_ptr(mem, c.pos());
            c.skip(4)?;
            let initial_object_list = loose_ptr(mem, c.pos());
            c.skip(4)?;
            let Some(family) = loose_ptr(mem, c.pos()) else { continue };
            let bank = mem.cursor(family.add(0x4E)).u8()? as usize;

            let states = read_states(mem, family)?;
            let mut sub_animations = Vec::new();
            for e in elements(mem, family.add(0x1C))? {
                let Some(r) = mem.pointer_at(e.add(4)) else { continue };
                let mut c = mem.cursor(r);
                let (frames, speed) = (c.u16()?, c.u8()?);
                let animation = mem.cursor(r.add(0x0C)).u16()?;
                let events = read_events(mem, r)?;
                sub_animations.push(SubAnimation { animation, frames, speed, events });
            }
            let mut table_ptrs: Vec<Ptr> = Vec::new();
            for p in [object_list, initial_object_list, loose_ptr(mem, family.add(0x28))].into_iter().flatten() {
                if !table_ptrs.contains(&p) {
                    table_ptrs.push(p);
                }
            }
            for e in elements(mem, family.add(0x2C))? {
                if !table_ptrs.contains(&e) {
                    table_ptrs.push(e);
                }
            }
            let mut object_tables = HashMap::new();
            for p in table_ptrs {
                let table = match table_cache.get(&p) {
                    Some(t) => t.clone(),
                    None => {
                        let t = read_object_list(mem, p, &mut out)?;
                        table_cache.insert(p, t.clone());
                        t
                    }
                };
                object_tables.insert(p, table);
            }
            let (objects, morph_targets) = object_list
                .and_then(|p| object_tables.get(&p))
                .map(|t| (t.objects.clone(), t.morph_targets.clone()))
                .unwrap_or_default();
            let placement = level.header.fix_character_placements.iter().find(|(at, _)| *at == node.at).map(|(_, t)| t.columns);
            let transform = placement.unwrap_or_else(|| level.scene.world_transform(id));
            let state = state.filter(|s| states.contains_key(s));
            out.characters.push(CharacterModel {
                node: id,
                transform,
                bank: bank.min(out.banks.len() - 1),
                state,
                states,
                sub_animations,
                objects,
                morph_targets,
                object_tables,
            });
        }
        Ok(out)
    }
}

fn read_object_list(mem: &Memory, list: Ptr, out: &mut Characters) -> Result<ObjectTable> {
    let mut table = ObjectTable::default();
    let mut l = mem.cursor(list);
    l.ptr()?;
    let entries = l.ptr()?;
    l.ptr()?;
    let count = l.u16()? as usize;
    if let Some(entries) = entries {
        for i in 0..count {
            let at = entries.add((i * 0x14) as u32);
            let entry = read_entry(mem, at, out)?;
            if entry.is_none() {
                if let Some(target) = read_morph_target(mem, at)? {
                    table.morph_targets.insert(i as u16, target);
                }
            }
            table.objects.push(entry);
        }
    }
    Ok(table)
}

fn read_states(mem: &Memory, family: Ptr) -> Result<HashMap<Ptr, State>> {
    let mut f = mem.cursor(family.add(0x10));
    let list = f.list()?;
    let mut states = HashMap::new();
    let mut at = list.head;
    for index in 0..list.count {
        let Some(s) = at else { break };
        let mut c = mem.cursor(s);
        let next_in_family = c.ptr()?;
        let anim_ref = c.ptr()?;
        let next = loose_ptr(mem, s.add(0x20));
        let speed = mem.cursor(s.add(0x31)).u8()?;
        let custom_bits = mem.cursor(s.add(0x33)).u8()?;
        let animation = match anim_ref {
            Some(r) => Some(mem.cursor(r.add(0x0C)).u16()?),
            None => None,
        };
        let keeps_zones = match anim_ref {
            Some(r) => mem.cursor(r.add(0x0F)).u8()? == 1,
            None => false,
        };
        let events = match anim_ref {
            Some(r) => read_events(mem, r)?,
            None => Vec::new(),
        };
        let mechanics = match loose_ptr(mem, s.add(0x24)) {
            Some(m) => Some(read_mechanics(mem, m)?),
            None => None,
        };
        let mut transitions = Vec::new();
        for t in elements(mem, s.add(0x08))? {
            let mut c = mem.cursor(t.add(4));
            let (target, via) = (c.ptr()?, c.ptr()?);
            let linking = c.u8()?;
            if let (Some(target), Some(via)) = (target, via) {
                transitions.push(Transition { target, via, linking });
            }
        }
        let mut prohibited = Vec::new();
        for p in elements(mem, s.add(0x14))? {
            prohibited.extend(mem.cursor(p.add(4)).ptr()?);
        }
        states.insert(s, State { at: s, index: index as u16, keeps_zones, animation, speed, next, custom_bits, mechanics, events, transitions, prohibited });
        at = next_in_family;
    }
    Ok(states)
}

/// The elements of a doubly linked list whose header is at `at`.
fn elements(mem: &Memory, at: Ptr) -> Result<Vec<Ptr>> {
    let list = mem.cursor(at).list()?;
    let mut out = Vec::new();
    let mut e = list.head;
    for _ in 0..list.count {
        let Some(p) = e else { break };
        out.push(p);
        e = mem.cursor(p).ptr()?;
    }
    Ok(out)
}

fn read_events(mem: &Memory, anim_ref: Ptr) -> Result<Vec<AnimEvent>> {
    let count = mem.cursor(anim_ref.add(0x0E)).u8()? as u32;
    let Some(at) = loose_ptr(mem, anim_ref.add(4)) else { return Ok(Vec::new()) };
    let mut events = Vec::with_capacity(count as usize);
    for i in 0..count {
        let e = at.add(i * 12);
        let what = loose_ptr(mem, e);
        let mut c = mem.cursor(e.add(4));
        let id = c.u16()?;
        let frame = c.u16()?;
        let channel = c.u16()? as i16;
        let (code, kind) = match what {
            Some(w) => {
                let mut c = mem.cursor(w);
                (c.u32()?, c.u32()?)
            }
            None => (0, u32::MAX),
        };
        events.push(AnimEvent { frame, channel, id, what, kind, code });
    }
    Ok(events)
}

fn read_mechanics(mem: &Memory, at: Ptr) -> Result<Mechanics> {
    let mut c = mem.cursor(at);
    let kind = c.u32()?;
    let flags = c.u32()?;
    let gravity = c.f32()?;
    let max_rebound = c.f32()?;
    c.u32()?;
    let slope_limit = c.f32()?;
    let inertia = [c.f32()?, c.f32()?, c.f32()?];
    let tilt_intensity = c.f32()?;
    let tilt_inertia = c.f32()?;
    let tilt_origin = c.f32()?;
    let max_inertia = [c.f32()?, c.f32()?, c.f32()?];
    Ok(Mechanics { kind, flags, gravity, max_rebound, slope_limit, inertia, tilt_intensity, tilt_inertia, tilt_origin, max_inertia })
}

fn read_entry(mem: &Memory, at: Ptr, out: &mut Characters) -> Result<Option<ObjectEntry>> {
    let mut c = mem.cursor(at);
    let scale_at = loose_ptr(mem, c.pos());
    c.skip(4)?;
    let physical = loose_ptr(mem, c.pos());
    c.skip(4)?;
    let a = c.u32()?;
    c.skip(4)?;
    let b = c.u32()?;
    let Some(physical) = physical.filter(|_| a != 0 || b != 0) else { return Ok(None) };
    let scale = match scale_at {
        Some(s) => {
            let mut s = mem.cursor(s);
            [s.f32()?, s.f32()?, s.f32()?]
        }
        None => [1.0; 3],
    };
    let Some(visual_set) = mem.cursor(physical).ptr()? else { return Ok(None) };
    let mut vs = mem.cursor(visual_set);
    vs.u32()?;
    let num_lods = vs.u16()?;
    let kind = vs.u16()?;
    if num_lods == 0 || kind != 0 {
        return Ok(None);
    }
    vs.ptr()?; // LOD distances
    let Some(lods) = vs.ptr()? else { return Ok(None) };
    let Some(mesh_at) = mem.cursor(lods).ptr()? else { return Ok(None) };
    if !out.meshes.contains_key(&mesh_at) {
        let mesh = Mesh::read(mem, mesh_at).map_err(|e| Error::Format(format!("character mesh {mesh_at}: {e}")))?;
        for m in mesh.parts.iter().filter_map(|p| p.material) {
            if !out.materials.contains_key(&m) {
                out.materials.insert(m, Material::read(mem, m)?);
            }
        }
        out.meshes.insert(mesh_at, mesh);
    }
    Ok(Some(ObjectEntry { scale, mesh: mesh_at }))
}

/// The morph target of an object list entry whose visual set is a patch.
fn read_morph_target(mem: &Memory, at: Ptr) -> Result<Option<MorphTarget>> {
    let mut c = mem.cursor(at);
    c.skip(4)?;
    let physical = loose_ptr(mem, c.pos());
    c.skip(4)?;
    let a = c.u32()?;
    c.skip(4)?;
    let b = c.u32()?;
    let Some(physical) = physical.filter(|_| a != 0 || b != 0) else { return Ok(None) };
    let Some(visual_set) = mem.cursor(physical).ptr()? else { return Ok(None) };
    let mut vs = mem.cursor(visual_set);
    vs.u32()?;
    let num_lods = vs.u16()?;
    let kind = vs.u16()?;
    if num_lods == 0 || kind != 1 {
        return Ok(None);
    }
    vs.ptr()?; // LOD distances
    let Some(lods) = vs.ptr()? else { return Ok(None) };
    let Some(patch) = mem.cursor(lods).ptr()? else { return Ok(None) };
    let mut p = mem.cursor(patch);
    let Some(mesh) = p.ptr()? else { return Ok(None) };
    let count = p.u32()? as usize;
    let Some(vertices_at) = p.ptr()? else { return Ok(None) };
    let mut v = mem.cursor(vertices_at);
    let vertices = (0..count)
        .map(|_| {
            let index = v.u16()?;
            v.u16()?;
            Ok((index, [v.f32()?, v.f32()?, v.f32()?]))
        })
        .collect::<Result<_>>()?;
    Ok(Some(MorphTarget { mesh, vertices }))
}
