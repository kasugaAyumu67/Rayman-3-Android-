//! The behaviour scripts (AI) of the characters.
//!
//! ```text
//! character:      0x0C ptr brain
//! brain:          ptr mind, u32, u32
//! mind:           ptr AI model, ptr intelligence (rules), ptr intelligence
//!                 (reflexes), ptr DSG memory, 4 bytes
//! intelligence:   ptr AI model, ptr action tree, ptr current behaviour,
//!                 ptr last behaviour, ptr action table, ptr default behaviour
//! DSG memory:     ptr → (ptr DSG layout), ptr initial buffer, ptr current buffer
//! AI model:       ptr rules → (ptr entries, u32 count), ptr reflexes (same),
//!                 ptr DSG layout, ptr macros → (ptr entries, u8 count, 3),
//!                 u32 flags
//! behaviour (12): ptr scripts, ptr schedule script, u8 script count, 3
//! macro (8):      ptr script, ptr
//! script:         ptr nodes (the scripts array holds one such pointer per script)
//! node (8):       u32 parameter, 2 bytes, u8 indent, u8 type;
//!                 the list ends with a node of indent 0
//! DSG layout:     ptr default buffer, ptr entries, u32 buffer length, u8 count, 3
//! DSG entry (16): u32 offset in the buffer, u32 type, u32 save type, u32 init type
//! ```
//!
//! A character's *rule* (normal behaviour) and *reflex* are the two
//! behaviours that run at a time; scripts switch between the behaviours of
//! the AI model. The nodes of a script are a tree in prefix order: a node's
//! children are the following nodes one level deeper. Statements sit at indent
//! 1; `If` has its condition as child and is followed by `Then` (and `Else`)
//! whose children are statements.
//!
//! DSG variables are a character's own memory: each AI model describes its
//! layout, each character with that model has two copies of the buffer (the
//! initial and the current state).

use std::collections::HashMap;

use super::ai_names as names;
use super::memory::{Cursor, Memory, Ptr};
use super::scene::NodeId;
use super::Level;
use crate::{Error, Result};

/// What a script node is, from its type byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    KeyWord,
    Condition,
    Operator,
    Function,
    Procedure,
    MetaAction,
    BeginMacro,
    EndMacro,
    EndTree,
    Field,
    DsgVar,
    DsgVarRef,
    Constant,
    Real,
    Button,
    ConstantVector,
    Vector,
    Mask,
    Module,
    DsgVarId,
    String,
    LipsSynchroRef,
    FamilyRef,
    PersoRef,
    ActionRef,
    SuperObjectRef,
    SoLinksRef,
    WayPointRef,
    TextRef,
    ComportRef,
    ModuleRef,
    SoundEventRef,
    ObjectTableRef,
    GameMaterialRef,
    VisualMaterial,
    ParticleGenerator,
    Color,
    ModelRef,
    Light,
    Caps,
    Graph,
    /// Runs a macro.
    SubRoutine,
    Unknown42,
    CineRef,
    GraphRef,
    Other(u8),
}

impl NodeKind {
    pub fn from_code(code: u8) -> NodeKind {
        use NodeKind::*;
        const TABLE: [NodeKind; 45] = [
            KeyWord, Condition, Operator, Function, Procedure, MetaAction, BeginMacro, EndMacro, EndTree, Field, DsgVar, DsgVarRef, Constant, Real, Button, ConstantVector,
            Vector, Mask, Module, DsgVarId, String, LipsSynchroRef, FamilyRef, PersoRef, ActionRef, SuperObjectRef, SoLinksRef, WayPointRef, TextRef, ComportRef, ModuleRef,
            SoundEventRef, ObjectTableRef, GameMaterialRef, VisualMaterial, ParticleGenerator, Color, ModelRef, Light, Caps, Graph, SubRoutine, Unknown42, CineRef, GraphRef,
        ];
        TABLE.get(code as usize).copied().unwrap_or(Other(code))
    }

    /// Whether the node's parameter is a pointer.
    pub fn has_pointer(self) -> bool {
        use NodeKind::*;
        matches!(
            self,
            Button | String | LipsSynchroRef | FamilyRef | PersoRef | ActionRef | SuperObjectRef | SoLinksRef | WayPointRef | ComportRef | ObjectTableRef | GameMaterialRef
                | VisualMaterial | ModelRef | SubRoutine | GraphRef | Graph | Light
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    /// The raw parameter: an index into one of the name tables, a number, or
    /// (for nodes that point somewhere) not meaningful: see `ptr`.
    pub param: u32,
    /// The pointer the parameter holds, for the kinds that have one.
    pub ptr: Option<Ptr>,
    pub kind: NodeKind,
    pub indent: u8,
}

impl Node {
    pub fn as_i32(&self) -> i32 {
        self.param as i32
    }

    pub fn as_f32(&self) -> f32 {
        f32::from_bits(self.param)
    }

    /// The name from the game's tables for keywords, conditions, operators,
    /// functions, procedures, meta actions and fields.
    pub fn name(&self) -> Option<&'static str> {
        let table = match self.kind {
            NodeKind::KeyWord => names::KEYWORDS,
            NodeKind::Condition => names::CONDITIONS,
            NodeKind::Operator => names::OPERATORS,
            NodeKind::Function => names::FUNCTIONS,
            NodeKind::Procedure => names::PROCEDURES,
            NodeKind::MetaAction => names::META_ACTIONS,
            NodeKind::Field => names::FIELDS,
            _ => return None,
        };
        table.get(self.param as usize).copied()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Script {
    /// Without the closing node of indent 0.
    pub nodes: Vec<Node>,
    /// Kind of the closing node.
    pub end: Option<NodeKind>,
}

/// A node with the nodes under it.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    pub node: Node,
    /// Index of the node in the script.
    pub index: usize,
    pub children: Vec<Tree>,
}

impl Script {
    /// The script's statements (the nodes at indent 1) with what hangs under them.
    pub fn trees(&self) -> Result<Vec<Tree>> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < self.nodes.len() {
            out.push(self.tree(&mut at, 1)?);
        }
        Ok(out)
    }

    fn tree(&self, at: &mut usize, indent: u8) -> Result<Tree> {
        let index = *at;
        let node = self.nodes[index];
        if node.indent != indent {
            return Err(Error::Format(format!("script node {index} has indent {} where {indent} is expected", node.indent)));
        }
        *at += 1;
        let mut children = Vec::new();
        while *at < self.nodes.len() && self.nodes[*at].indent > indent {
            children.push(self.tree(at, indent + 1)?);
        }
        Ok(Tree { node, index, children })
    }
}

#[derive(Debug, Clone)]
pub struct Behavior {
    /// Where it is: what `ComportRef` nodes and the minds point to.
    pub at: Ptr,
    pub scripts: Vec<Script>,
    pub schedule: Option<Script>,
}

#[derive(Debug, Clone)]
pub struct Macro {
    pub at: Ptr,
    pub script: Script,
}

/// The type of a DSG variable (the game's numbering for Rayman 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DsgType {
    Boolean,
    Byte,
    UByte,
    Short,
    UShort,
    Int,
    UInt,
    Float,
    Vector,
    List,
    Comport,
    Action,
    Caps,
    Input,
    SoundEvent,
    Light,
    GameMaterial,
    VisualMaterial,
    Perso,
    WayPoint,
    Graph,
    Text,
    SuperObject,
    SoLinks,
    IntegerArray,
    FloatArray,
    VectorArray,
    PersoArray,
    WayPointArray,
    GraphArray,
    TextArray,
    SuperObjectArray,
    SoLinksArray,
    SoundEventArray,
    VisualMatArray,
}

impl DsgType {
    pub fn from_code(code: u32) -> Option<DsgType> {
        use DsgType::*;
        const TABLE: [DsgType; 35] = [
            Boolean, Byte, UByte, Short, UShort, Int, UInt, Float, Vector, List, Comport, Action, Caps, Input, SoundEvent, Light, GameMaterial, VisualMaterial, Perso, WayPoint,
            Graph, Text, SuperObject, SoLinks, IntegerArray, FloatArray, VectorArray, PersoArray, WayPointArray, GraphArray, TextArray, SuperObjectArray, SoLinksArray,
            SoundEventArray, VisualMatArray,
        ];
        TABLE.get(code as usize).copied()
    }

    /// The type of the elements, for arrays.
    pub fn element(self) -> Option<DsgType> {
        use DsgType::*;
        Some(match self {
            IntegerArray => Int,
            FloatArray => Float,
            VectorArray => Vector,
            PersoArray => Perso,
            WayPointArray => WayPoint,
            GraphArray => Graph,
            TextArray => Text,
            SuperObjectArray => SuperObject,
            SoLinksArray => SoLinks,
            SoundEventArray => SoundEvent,
            VisualMatArray => VisualMaterial,
            _ => return None,
        })
    }
}

/// A value of a DSG variable.
#[derive(Debug, Clone, PartialEq)]
pub enum DsgValue {
    Bool(bool),
    /// All whole numbers (byte, short, int and unsigned ones).
    Int(i64),
    Float(f32),
    Vector([f32; 3]),
    /// Characters, states, behaviours, waypoints and the like: where they are.
    Pointer(Option<Ptr>),
    /// Text handles, capabilities, sound events: numbers the engine gives meaning to.
    Raw(u32),
    /// A list: how many entries are in use, and all the slots.
    List { used: u8, slots: Vec<(u32, Option<Ptr>)> },
    Array(Vec<DsgValue>),
}

#[derive(Debug, Clone, Copy)]
pub struct DsgEntry {
    pub offset: u32,
    pub ty: DsgType,
    /// How the variable is saved and initialised (bit fields).
    pub save: u32,
    pub init: u32,
}

#[derive(Debug, Clone, Default)]
pub struct DsgLayout {
    pub entries: Vec<DsgEntry>,
    /// The variables' values in the layout's own default buffer.
    pub defaults: Vec<DsgValue>,
}

#[derive(Debug, Clone)]
pub struct AiModel {
    pub at: Ptr,
    pub rules: Vec<Behavior>,
    pub reflexes: Vec<Behavior>,
    pub macros: Vec<Macro>,
    pub dsg: DsgLayout,
    pub flags: u32,
}

impl AiModel {
    pub fn behavior(&self, reflex: bool, index: usize) -> Option<&Behavior> {
        if reflex { self.reflexes.get(index) } else { self.rules.get(index) }
    }
}

/// The AI of one character.
#[derive(Debug, Clone)]
pub struct Mind {
    pub node: NodeId,
    pub model: Ptr,
    /// The behaviours it starts with.
    pub rule: Option<Ptr>,
    pub reflex: Option<Ptr>,
    pub default_rule: Option<Ptr>,
    pub default_reflex: Option<Ptr>,
    /// The values of its DSG variables at the start of the level (the current buffer).
    pub values: Vec<DsgValue>,
    /// And the initial buffer, which the engine resets to.
    pub initial: Vec<DsgValue>,
}

/// Where a behaviour is, in the models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BehaviorRef {
    pub model: Ptr,
    pub reflex: bool,
    pub index: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Ai {
    pub models: HashMap<Ptr, AiModel>,
    pub minds: Vec<Mind>,
    /// Text of string nodes, by where the text is.
    pub strings: HashMap<Ptr, String>,
    behaviors: HashMap<Ptr, BehaviorRef>,
    macros: HashMap<Ptr, (Ptr, usize)>,
}

/// What scripts name by pointer: the places, graphs and super objects of the level.
#[derive(Debug, Default)]
pub struct References {
    pub waypoints: std::collections::HashSet<Ptr>,
    pub graphs: std::collections::HashSet<Ptr>,
    pub super_objects: std::collections::HashSet<Ptr>,
    /// Visual materials, which effects draw with (`LaunchAGO`).
    pub visual_materials: std::collections::HashSet<Ptr>,
}

const MAX_NODES: usize = 1 << 16;

impl Ai {
    pub fn read(level: &Level) -> Result<Ai> {
        let mem = &level.memory;
        let mut ai = Ai::default();
        for (id, node) in level.scene.nodes.iter().enumerate() {
            let Some(brain) = node.character.as_ref().and_then(|c| c.brain) else { continue };
            if let Some(mind) = ai.read_mind(mem, id, brain)? {
                ai.minds.push(mind);
            }
        }
        Ok(ai)
    }

    /// Every waypoint, graph, super object and visual material a script or a
    /// variable of a mind names (variables as they are and as they start).
    pub fn references(&self) -> References {
        let mut r = References::default();
        let add = |ty: DsgType, v: &DsgValue, r: &mut References| match (ty, v) {
            (DsgType::WayPoint, DsgValue::Pointer(Some(p))) => {
                r.waypoints.insert(*p);
            }
            (DsgType::Graph, DsgValue::Pointer(Some(p))) => {
                r.graphs.insert(*p);
            }
            (DsgType::SuperObject, DsgValue::Pointer(Some(p))) => {
                r.super_objects.insert(*p);
            }
            (DsgType::VisualMaterial, DsgValue::Pointer(Some(p))) => {
                r.visual_materials.insert(*p);
            }
            (DsgType::WayPointArray | DsgType::GraphArray | DsgType::SuperObjectArray | DsgType::VisualMatArray, DsgValue::Array(items)) => {
                for i in items {
                    if let DsgValue::Pointer(Some(p)) = i {
                        match ty {
                            DsgType::WayPointArray => r.waypoints.insert(*p),
                            DsgType::GraphArray => r.graphs.insert(*p),
                            DsgType::VisualMatArray => r.visual_materials.insert(*p),
                            _ => r.super_objects.insert(*p),
                        };
                    }
                }
            }
            _ => {}
        };
        for mind in &self.minds {
            let Some(model) = self.model(mind.model) else { continue };
            for (e, v) in model.dsg.entries.iter().zip(mind.values.iter().chain(&mind.initial)) {
                add(e.ty, v, &mut r);
            }
        }
        let nodes = |list: &[Node], r: &mut References| {
            for n in list {
                let Some(p) = n.ptr else { continue };
                match n.kind {
                    NodeKind::WayPointRef => r.waypoints.insert(p),
                    NodeKind::GraphRef | NodeKind::Graph => r.graphs.insert(p),
                    NodeKind::SuperObjectRef => r.super_objects.insert(p),
                    NodeKind::VisualMaterial => r.visual_materials.insert(p),
                    _ => false,
                };
            }
        };
        for model in self.models.values() {
            for b in model.rules.iter().chain(&model.reflexes) {
                for s in &b.scripts {
                    nodes(&s.nodes, &mut r);
                }
            }
            for m in &model.macros {
                nodes(&m.script.nodes, &mut r);
            }
        }
        r
    }

    /// An AI made of given models and minds, with their behaviours and macros indexed as when read.
    pub fn from_parts(models: Vec<AiModel>, minds: Vec<Mind>, strings: HashMap<Ptr, String>) -> Ai {
        let mut ai = Ai { minds, strings, ..Ai::default() };
        for model in models {
            for (reflex, list) in [(false, &model.rules), (true, &model.reflexes)] {
                for (index, b) in list.iter().enumerate() {
                    ai.behaviors.insert(b.at, BehaviorRef { model: model.at, reflex, index });
                }
            }
            for (index, m) in model.macros.iter().enumerate() {
                ai.macros.insert(m.at, (model.at, index));
            }
            ai.models.insert(model.at, model);
        }
        ai
    }

    pub fn model(&self, at: Ptr) -> Option<&AiModel> {
        self.models.get(&at)
    }

    pub fn behavior_ref(&self, at: Ptr) -> Option<BehaviorRef> {
        self.behaviors.get(&at).copied()
    }

    pub fn behavior(&self, at: Ptr) -> Option<&Behavior> {
        let r = self.behaviors.get(&at)?;
        self.models.get(&r.model)?.behavior(r.reflex, r.index)
    }

    /// The model and index of the macro at `at`.
    pub fn macro_at(&self, at: Ptr) -> Option<&Macro> {
        let (model, index) = self.macros.get(&at)?;
        self.models.get(model)?.macros.get(*index)
    }

    fn read_mind(&mut self, mem: &Memory, node: NodeId, brain: Ptr) -> Result<Option<Mind>> {
        let mut c = mem.cursor(brain);
        let Some(mind_at) = c.ptr()? else { return Ok(None) };
        let mut c = mem.cursor(mind_at);
        let Some(model) = c.ptr()? else { return Ok(None) };
        let rules = c.ptr()?;
        let reflexes = c.ptr()?;
        let dsg_mem = c.ptr()?;
        self.read_model(mem, model)?;

        let intelligence = |at: Option<Ptr>| -> Result<(Option<Ptr>, Option<Ptr>)> {
            let Some(at) = at else { return Ok((None, None)) };
            let mut c = mem.cursor(at);
            c.ptr()?; // model
            c.ptr()?; // action tree
            let current = c.ptr()?;
            c.ptr()?; // last
            c.ptr()?; // action table
            let default = c.ptr()?;
            Ok((current, default))
        };
        let (rule, default_rule) = intelligence(rules)?;
        let (reflex, default_reflex) = intelligence(reflexes)?;

        let layout = &self.models[&model].dsg;
        let (mut values, mut initial) = (Vec::new(), Vec::new());
        if let Some(dsg_mem) = dsg_mem {
            let mut c = mem.cursor(dsg_mem);
            let layout_ptr = c.ptr()?;
            let initial_buffer = c.ptr()?;
            let current_buffer = c.ptr()?;
            // the layout the character's memory was made from
            let own = match layout_ptr {
                Some(p) => mem.cursor(p).ptr()?,
                None => None,
            };
            let own_layout;
            let layout = match own {
                Some(p) => {
                    own_layout = read_dsg_layout(mem, p)?;
                    &own_layout
                }
                None => layout,
            };
            if let Some(buffer) = current_buffer {
                values = read_buffer(mem, buffer, layout)?;
            }
            if let Some(buffer) = initial_buffer {
                initial = read_buffer(mem, buffer, layout)?;
            }
        }
        Ok(Some(Mind { node, model, rule, reflex, default_rule, default_reflex, values, initial }))
    }

    fn read_model(&mut self, mem: &Memory, at: Ptr) -> Result<()> {
        if self.models.contains_key(&at) {
            return Ok(());
        }
        let mut c = mem.cursor(at);
        let rules = c.ptr()?;
        let reflexes = c.ptr()?;
        let dsg = c.ptr()?;
        let macros = c.ptr()?;
        let flags = c.u32()?;

        let read_behaviors = |list: Option<Ptr>, this: &mut Ai, reflex: bool| -> Result<Vec<Behavior>> {
            let Some(list) = list else { return Ok(Vec::new()) };
            let mut c = mem.cursor(list);
            let entries = c.ptr()?;
            let count = c.u32()? as usize;
            let mut out = Vec::new();
            let Some(entries) = entries else { return Ok(out) };
            for i in 0..count {
                let b = read_behavior(mem, entries.add((i * 12) as u32), &mut this.strings)?;
                this.behaviors.insert(b.at, BehaviorRef { model: at, reflex, index: i });
                out.push(b);
            }
            Ok(out)
        };
        let rules = read_behaviors(rules, self, false)?;
        let reflexes = read_behaviors(reflexes, self, true)?;

        let mut macro_list = Vec::new();
        if let Some(list) = macros {
            let mut c = mem.cursor(list);
            let entries = c.ptr()?;
            let count = c.u8()? as usize;
            if let Some(entries) = entries {
                for i in 0..count {
                    let at_macro = entries.add((i * 8) as u32);
                    let mut c = mem.cursor(at_macro);
                    let script = match c.ptr()? {
                        Some(p) => read_script_at(mem, p, &mut self.strings)?,
                        None => Script::default(),
                    };
                    self.macros.insert(at_macro, (at, i));
                    macro_list.push(Macro { at: at_macro, script });
                }
            }
        }
        let layout = match dsg {
            Some(p) => read_dsg_layout(mem, p)?,
            None => DsgLayout::default(),
        };
        self.models.insert(at, AiModel { at, rules, reflexes, macros: macro_list, dsg: layout, flags });
        Ok(())
    }
}

/// A script given by a pointer to the pointer to its nodes.
fn read_script_at(mem: &Memory, holder: Ptr, strings: &mut HashMap<Ptr, String>) -> Result<Script> {
    let mut c = mem.cursor(holder);
    let Some(nodes) = c.ptr()? else { return Ok(Script::default()) };
    read_nodes(mem, nodes, strings)
}

fn read_nodes(mem: &Memory, at: Ptr, strings: &mut HashMap<Ptr, String>) -> Result<Script> {
    let mut script = Script::default();
    for i in 0..MAX_NODES {
        let node_at = at.add((i * 8) as u32);
        let mut c = mem.cursor(node_at);
        let param = c.u32()?;
        let ptr = mem.pointer_at(node_at);
        c.skip(2)?;
        let indent = c.u8()?;
        let kind = NodeKind::from_code(c.u8()?);
        if indent == 0 {
            script.end = Some(kind);
            return Ok(script);
        }
        if kind == NodeKind::String {
            if let Some(p) = ptr {
                if !strings.contains_key(&p) {
                    strings.insert(p, mem.cursor(p).c_str()?);
                }
            }
        }
        script.nodes.push(Node { param, ptr, kind, indent });
    }
    Err(Error::Format(format!("script at {at} has no end within {MAX_NODES} nodes")))
}

fn read_behavior(mem: &Memory, at: Ptr, strings: &mut HashMap<Ptr, String>) -> Result<Behavior> {
    let mut c = mem.cursor(at);
    let scripts = c.ptr()?;
    let schedule = c.ptr()?;
    let count = c.u8()? as usize;
    let mut list = Vec::new();
    if let Some(scripts) = scripts {
        for i in 0..count {
            list.push(read_script_at(mem, scripts.add((i * 4) as u32), strings)?);
        }
    }
    let schedule = match schedule {
        Some(p) => Some(read_script_at(mem, p, strings)?),
        None => None,
    };
    Ok(Behavior { at, scripts: list, schedule })
}

fn read_dsg_layout(mem: &Memory, at: Ptr) -> Result<DsgLayout> {
    let mut c = mem.cursor(at);
    let buffer = c.ptr()?;
    let entries_at = c.ptr()?;
    let _length = c.u32()?;
    let count = c.u8()? as usize;
    let mut entries = Vec::new();
    if let Some(entries_at) = entries_at {
        for i in 0..count {
            let mut c = mem.cursor(entries_at.add((i * 16) as u32));
            let offset = c.u32()?;
            let code = c.u32()?;
            let ty = DsgType::from_code(code).ok_or_else(|| Error::Format(format!("DSG variable {i} at {at} has unknown type {code}")))?;
            entries.push(DsgEntry { offset, ty, save: c.u32()?, init: c.u32()? });
        }
    }
    let layout = DsgLayout { entries, defaults: Vec::new() };
    let defaults = match buffer {
        Some(b) if !layout.entries.is_empty() => read_buffer(mem, b, &layout)?,
        _ => Vec::new(),
    };
    Ok(DsgLayout { defaults, ..layout })
}

fn read_buffer(mem: &Memory, buffer: Ptr, layout: &DsgLayout) -> Result<Vec<DsgValue>> {
    layout.entries.iter().map(|e| read_value(&mut mem.cursor(buffer.add(e.offset)), e.ty)).collect()
}

/// A pointer field that may hold something else (zero, or a number).
fn loose_ptr(c: &mut Cursor) -> Result<Option<Ptr>> {
    let at = c.pos();
    c.u32()?;
    Ok(c.memory().pointer_at(at))
}

fn read_value(c: &mut Cursor, ty: DsgType) -> Result<DsgValue> {
    use DsgType::*;
    Ok(match ty {
        Boolean => DsgValue::Bool(c.u8()? != 0),
        Byte => DsgValue::Int(c.u8()? as i8 as i64),
        UByte => DsgValue::Int(c.u8()? as i64),
        Short => DsgValue::Int(c.u16()? as i16 as i64),
        UShort => DsgValue::Int(c.u16()? as i64),
        Int => DsgValue::Int(c.i32()? as i64),
        UInt => DsgValue::Int(c.u32()? as i64),
        Float => DsgValue::Float(c.f32()?),
        Vector => DsgValue::Vector([c.f32()?, c.f32()?, c.f32()?]),
        List => {
            let used = c.u8()?;
            let max = c.u8()? as usize;
            c.skip(2)?;
            let mut slots = Vec::with_capacity(max);
            for _ in 0..max {
                let at = c.pos();
                let value = c.u32()?;
                slots.push((value, c.memory().pointer_at(at)));
            }
            DsgValue::List { used, slots }
        }
        Comport | Action | Input | Light | GameMaterial | VisualMaterial | Perso | WayPoint | Graph | SuperObject => DsgValue::Pointer(loose_ptr(c)?),
        Caps | SoundEvent | SoLinks | Text => DsgValue::Raw(c.u32()?),
        IntegerArray | FloatArray | VectorArray | PersoArray | WayPointArray | GraphArray | TextArray | SuperObjectArray | SoLinksArray | SoundEventArray | VisualMatArray => {
            let code = c.u32()?;
            let length = c.u8()? as usize;
            c.skip(3)?;
            let element = DsgType::from_code(code).ok_or_else(|| Error::Format(format!("array of unknown element type {code} at {}", c.pos())))?;
            if ty.element() != Some(element) {
                return Err(Error::Format(format!("{ty:?} holds {element:?} at {}", c.pos())));
            }
            let mut items = Vec::with_capacity(length);
            for _ in 0..length {
                items.push(read_value(c, element)?);
            }
            DsgValue::Array(items)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(indent: u8, kind: NodeKind, param: u32) -> Node {
        Node { param, ptr: None, kind, indent }
    }

    #[test]
    fn the_tables_have_the_sizes_the_game_has() {
        assert_eq!((names::KEYWORDS.len(), names::OPERATORS.len(), names::CONDITIONS.len()), (37, 29, 178));
        assert_eq!((names::FUNCTIONS.len(), names::PROCEDURES.len(), names::FIELDS.len(), names::META_ACTIONS.len()), (451, 876, 20, 12));
        assert_eq!(names::KEYWORDS[16], "Then");
        // the five functions raymap lacks sit before the colour functions
        assert_eq!(names::FUNCTIONS[79], "CountGeneratedObjects");
        assert_eq!(names::FUNCTIONS[93], "ColorRedGreenBlue");
        assert_eq!(names::FUNCTIONS[114], "PAD2_GetGlobalVector");
        assert_eq!(names::FUNCTIONS[117], "PAD2_GetAnalogForce");
        assert_eq!(names::FUNCTIONS[206], "NetworkGetIndexOfWPInMSWay");
        assert_eq!(names::FUNCTIONS[208], "NetworkTestTheEnds");
        assert_eq!(names::FUNCTIONS[213], "NetworkGetTypeOfWP");
        assert_eq!(names::FUNCTIONS[245], "GetPersoSighting");
        assert_eq!(names::FUNCTIONS[448], "AGO_GetHandle");
        assert_eq!(node(1, NodeKind::KeyWord, 17).name(), Some("Else"));
        assert_eq!(node(1, NodeKind::Constant, 17).name(), None);
    }

    #[test]
    fn node_types_follow_the_games_numbering() {
        assert_eq!(NodeKind::from_code(0), NodeKind::KeyWord);
        assert_eq!(NodeKind::from_code(8), NodeKind::EndTree);
        assert_eq!(NodeKind::from_code(11), NodeKind::DsgVarRef);
        assert_eq!(NodeKind::from_code(24), NodeKind::ActionRef);
        assert_eq!(NodeKind::from_code(41), NodeKind::SubRoutine);
        assert_eq!(NodeKind::from_code(44), NodeKind::GraphRef);
        assert_eq!(NodeKind::from_code(99), NodeKind::Other(99));
        assert_eq!(DsgType::from_code(7), Some(DsgType::Float));
        assert_eq!(DsgType::from_code(24).and_then(DsgType::element), Some(DsgType::Int));
        assert_eq!(DsgType::from_code(35), None);
    }

    #[test]
    fn a_script_is_a_tree_by_indent() {
        // if (cond(a, b)) { proc(1) } else { proc(2) }   then another statement
        let script = Script {
            nodes: vec![
                node(1, NodeKind::KeyWord, 0),
                node(2, NodeKind::Condition, 4),
                node(3, NodeKind::Constant, 1),
                node(3, NodeKind::Constant, 2),
                node(1, NodeKind::KeyWord, 16),
                node(2, NodeKind::Procedure, 7),
                node(3, NodeKind::Constant, 1),
                node(1, NodeKind::KeyWord, 17),
                node(2, NodeKind::Procedure, 7),
                node(1, NodeKind::Procedure, 9),
            ],
            end: Some(NodeKind::EndTree),
        };
        let trees = script.trees().unwrap();
        assert_eq!(trees.len(), 4);
        assert_eq!(trees[0].children.len(), 1);
        assert_eq!(trees[0].children[0].children.len(), 2);
        assert_eq!(trees[1].children[0].children.len(), 1);
        assert_eq!((trees[2].index, trees[3].index), (7, 9));
        // a node that jumps two levels down is a broken script
        let broken = Script { nodes: vec![node(1, NodeKind::KeyWord, 0), node(3, NodeKind::Constant, 1)], end: None };
        assert!(broken.trees().is_err());
    }
}
