//! Scripts as readable text: a disassembler for the behaviour scripts, to see
//! what the game does and to check that the tree is read right. The output
//! is C-like pseudo-code, not something to compile.

use std::collections::HashMap;
use std::fmt::Write;

use super::ai::{Ai, DsgLayout, DsgValue, NodeKind, Script, Tree};
use super::memory::Ptr;
use super::Level;

/// What pointers in scripts point at, by name.
#[derive(Debug, Default)]
pub struct Names {
    /// Characters, by where their data is.
    pub persos: HashMap<Ptr, String>,
    /// States (actions), as `family.state N`.
    pub states: HashMap<Ptr, String>,
    /// AI models, by name of a character that uses them.
    pub models: HashMap<Ptr, String>,
    /// The first language's texts.
    pub texts: Vec<String>,
    /// Language-independent misc texts (handles `>= MISC_TEXT_OFFSET`).
    pub misc_texts: Vec<String>,
}

impl Names {
    pub fn new(level: &Level, ai: &Ai) -> Names {
        let mut names = Names::default();
        let mem = &level.memory;
        for node in &level.scene.nodes {
            let (Some(c), Some(data)) = (&node.character, node.data) else { continue };
            names.persos.insert(data, node.title());
            if let Some(model) = &c.model {
                for mind in ai.minds.iter().filter(|m| level.scene.nodes[m.node].data == Some(data)) {
                    names.models.entry(mind.model).or_insert_with(|| model.clone());
                }
            }
        }
        for family in &level.families {
            let label = family.name.clone().unwrap_or_else(|| format!("family{}", family.index));
            let mut cursor = mem.cursor(family.at.add(0x10));
            let Ok(list) = cursor.list() else { continue };
            let mut at = list.head;
            for i in 0..list.count {
                let Some(s) = at else { break };
                names.states.insert(s, format!("{label}.state{i}"));
                at = mem.cursor(s).ptr().ok().flatten();
            }
        }
        if let Some(language) = level.fix.languages.first() {
            names.texts = language.texts.entries.clone();
        }
        names.misc_texts = level.fix.misc_texts.entries.clone();
        names
    }

    pub fn text(&self, id: u32) -> Option<&str> {
        if id >= super::fix::MISC_TEXT_OFFSET {
            self.misc_texts.get((id - super::fix::MISC_TEXT_OFFSET) as usize).map(String::as_str)
        } else {
            self.texts.get(id as usize).map(String::as_str)
        }
    }

    fn perso(&self, p: Option<Ptr>) -> String {
        match p {
            Some(p) => self.persos.get(&p).map_or_else(|| format!("perso@{p}"), |n| format!("{n:?}")),
            None => "null".into(),
        }
    }

    /// A model's name.
    pub fn model(&self, p: Ptr) -> String {
        self.models.get(&p).cloned().unwrap_or_else(|| format!("model@{p}"))
    }
}

pub struct Printer<'a> {
    pub ai: &'a Ai,
    pub names: &'a Names,
    /// The DSG layout of the model the script belongs to.
    pub dsg: Option<&'a DsgLayout>,
}

/// What a behaviour is called: `Model.rule[3]`.
pub fn behavior_name(ai: &Ai, names: &Names, at: Ptr) -> String {
    match ai.behavior_ref(at) {
        Some(r) => format!("{}.{}[{}]", names.model(r.model), if r.reflex { "reflex" } else { "rule" }, r.index),
        None => format!("behavior@{at}"),
    }
}

impl Printer<'_> {
    /// The whole script, one statement per line, blocks indented.
    pub fn script(&self, script: &Script) -> String {
        let mut out = String::new();
        match script.trees() {
            Ok(trees) => {
                for t in &trees {
                    self.statement(t, 0, &mut out);
                }
            }
            Err(e) => {
                let _ = writeln!(out, "// broken script: {e}");
            }
        }
        out
    }

    fn statement(&self, t: &Tree, depth: usize, out: &mut String) {
        let pad = "  ".repeat(depth);
        match (t.node.kind, t.node.name()) {
            (NodeKind::KeyWord, Some(k)) if k.starts_with("If") => {
                let cond = t.children.first().map_or("?".into(), |c| self.expr(c));
                let cond = match k.trim() {
                    "If" => cond,
                    "IfNot" => format!("!({cond})"),
                    "IfDebug" => format!("debug && {cond}"),
                    "IfNotU64" => "!u64".to_string(),
                    other => {
                        // IfN: looked at on every Nth turn of the mind only, false on
                        // the others; IfNotN holds there when the condition doesn't
                        let (not, n) = other.strip_prefix("IfNot").map_or_else(|| (false, &other[2..]), |n| (true, n));
                        if not { format!("turn % {n} == 0 && !({cond})") } else { format!("turn % {n} == 0 && {cond}") }
                    }
                };
                let _ = writeln!(out, "{pad}if ({cond})");
            }
            (NodeKind::KeyWord, Some("Then")) => {
                let _ = writeln!(out, "{pad}{{");
                for c in &t.children {
                    self.statement(c, depth + 1, out);
                }
                let _ = writeln!(out, "{pad}}}");
            }
            (NodeKind::KeyWord, Some("Else")) => {
                let _ = writeln!(out, "{pad}else {{");
                for c in &t.children {
                    self.statement(c, depth + 1, out);
                }
                let _ = writeln!(out, "{pad}}}");
            }
            (NodeKind::Procedure, Some("Boucle")) => {
                let _ = writeln!(out, "{pad}loop ({}) {{", t.children.first().map_or("?".into(), |c| self.expr(c)));
            }
            (NodeKind::Procedure, Some("FinBoucle")) => {
                let _ = writeln!(out, "{pad}}}");
            }
            _ => {
                let _ = writeln!(out, "{pad}{};", self.expr(t));
            }
        }
    }

    fn args(&self, t: &Tree) -> String {
        t.children.iter().map(|c| self.expr(c)).collect::<Vec<_>>().join(", ")
    }

    /// An expression (or a statement written as one).
    pub fn expr(&self, t: &Tree) -> String {
        let n = &t.node;
        let child = |i: usize| t.children.get(i).map_or("?".to_string(), |c| self.expr(c));
        match n.kind {
            NodeKind::KeyWord => n.name().map_or(format!("keyword{}", n.param), |k| k.trim().to_string()),
            NodeKind::Condition => match n.name() {
                Some("Cond_And") => format!("({} && {})", child(0), child(1)),
                Some("Cond_Or") => format!("({} || {})", child(0), child(1)),
                Some("Cond_Not") => format!("!{}", child(0)),
                Some("Cond_XOR") => format!("({} ^ {})", child(0), child(1)),
                Some("Cond_Equal") => format!("({} == {})", child(0), child(1)),
                Some("Cond_Different") => format!("({} != {})", child(0), child(1)),
                Some("Cond_Lesser") => format!("({} < {})", child(0), child(1)),
                Some("Cond_Greater") => format!("({} > {})", child(0), child(1)),
                Some("Cond_LesserOrEqual") => format!("({} <= {})", child(0), child(1)),
                Some("Cond_GreaterOrEqual") => format!("({} >= {})", child(0), child(1)),
                Some(name) => format!("{name}({})", self.args(t)),
                None => format!("condition{}({})", n.param, self.args(t)),
            },
            NodeKind::Operator => match n.name() {
                Some("Operator_Plus") => format!("({} + {})", child(0), child(1)),
                Some("Operator_Minus") => format!("({} - {})", child(0), child(1)),
                Some("Operator_Mul") => format!("({} * {})", child(0), child(1)),
                Some("Operator_Div") => format!("({} / {})", child(0), child(1)),
                Some("Operator_Mod") => format!("({} % {})", child(0), child(1)),
                Some("Operator_UnaryMinus") | Some("Operator_VectorUnaryMinus") => format!("-{}", child(0)),
                Some("Operator_PlusAffect") => format!("{} += {}", child(0), child(1)),
                Some("Operator_MinusAffect") => format!("{} -= {}", child(0), child(1)),
                Some("Operator_MulAffect") => format!("{} *= {}", child(0), child(1)),
                Some("Operator_DivAffect") => format!("{} /= {}", child(0), child(1)),
                Some("Operator_PlusPlusAffect") => format!("{}++", child(0)),
                Some("Operator_MinusMinusAffect") => format!("{}--", child(0)),
                Some("Operator_Affect") => format!("{} = {}", child(0), child(1)),
                Some("Operator_AffectArray") => format!("{}[{}] = {}", child(0), child(1), child(2)),
                Some("Operator_Dot") => format!("{}.{}", child(0), child(1)),
                Some(".X") => format!("{}.x", child(0)),
                Some(".Y") => format!("{}.y", child(0)),
                Some(".Z") => format!("{}.z", child(0)),
                Some(".X:=") => format!("{}.x = {}", child(0), child(1)),
                Some(".Y:=") => format!("{}.y = {}", child(0), child(1)),
                Some(".Z:=") => format!("{}.z = {}", child(0), child(1)),
                Some("Operator_VectorPlusVector") => format!("({} + {})", child(0), child(1)),
                Some("Operator_VectorMinusVector") => format!("({} - {})", child(0), child(1)),
                Some("Operator_VectorMulScalar") => format!("({} * {})", child(0), child(1)),
                Some("Operator_VectorDivScalar") => format!("({} / {})", child(0), child(1)),
                Some("Operator_Ultra") => format!("{}.({})", child(0), child(1)),
                Some("Operator_ModelCast") => format!("(({}){})", child(0), child(1)),
                Some("Operator_Array") => format!("{}[{}]", child(0), child(1)),
                Some(other) => format!("{other}({})", self.args(t)),
                None => format!("operator{}({})", n.param, self.args(t)),
            },
            NodeKind::Function => match n.name() {
                Some("TernOp") => format!("({} ? {} : {})", child(0), child(1), child(2)),
                Some(name) => format!("{name}({})", self.args(t)),
                None => format!("function{}({})", n.param, self.args(t)),
            },
            NodeKind::Procedure => match n.name() {
                Some(name) => format!("{name}({})", self.args(t)),
                None => format!("procedure{}({})", n.param, self.args(t)),
            },
            NodeKind::MetaAction => format!("{}({})", n.name().unwrap_or("metaAction"), self.args(t)),
            NodeKind::Field => match n.name() {
                Some(name) if t.children.is_empty() => name.to_string(),
                Some(name) => format!("{name}({})", self.args(t)),
                None => format!("field{}", n.param),
            },
            NodeKind::DsgVarRef | NodeKind::DsgVar | NodeKind::DsgVarId => {
                let ty = self.dsg.and_then(|d| d.entries.get(n.param as usize)).map(|e| format!("{:?}", e.ty)).unwrap_or_else(|| "?".into());
                format!("{ty}_{}", n.param)
            }
            NodeKind::Constant => n.as_i32().to_string(),
            NodeKind::Real => format!("{}f", n.as_f32()),
            NodeKind::Mask => format!("mask({:#06x})", n.param as u16),
            NodeKind::Vector => format!("vec({})", self.args(t)),
            NodeKind::ConstantVector => format!("constvec@{:#x}", n.param),
            NodeKind::Button => format!("button@{}", n.ptr.map_or("?".into(), |p| p.to_string())),
            NodeKind::String => match n.ptr.and_then(|p| self.ai.strings.get(&p)) {
                Some(s) => format!("{s:?}"),
                None => "string?".into(),
            },
            NodeKind::TextRef => match self.names.text(n.param) {
                Some(s) => format!("text({:?})", s),
                None => format!("text#{}", n.param),
            },
            NodeKind::PersoRef => self.names.perso(n.ptr),
            NodeKind::ActionRef => n.ptr.and_then(|p| self.names.states.get(&p)).cloned().unwrap_or_else(|| format!("action@{}", n.ptr.map_or("?".into(), |p| p.to_string()))),
            NodeKind::ComportRef => n.ptr.map_or("noBehavior".into(), |p| behavior_name(self.ai, self.names, p)),
            NodeKind::SubRoutine => match n.ptr.and_then(|p| self.ai.macro_at(p).map(|_| p)) {
                Some(p) => format!("macro@{p}()"),
                None => "macro?()".into(),
            },
            NodeKind::ModelRef => n.ptr.map_or("model?".into(), |p| format!("model({})", self.names.model(p))),
            NodeKind::SuperObjectRef => format!("superObject@{}", n.ptr.map_or("?".into(), |p| p.to_string())),
            NodeKind::WayPointRef => format!("waypoint@{}", n.ptr.map_or("?".into(), |p| p.to_string())),
            NodeKind::Caps => format!("caps({:#x})", n.param),
            NodeKind::SoundEventRef => format!("sound({:#x})", n.param),
            other => format!("{other:?}({:#x})", n.param),
        }
    }
}

/// A DSG value as text.
pub fn value_text(names: &Names, ai: &Ai, v: &DsgValue) -> String {
    match v {
        DsgValue::Bool(b) => b.to_string(),
        DsgValue::Int(i) => i.to_string(),
        DsgValue::Float(f) => format!("{f}"),
        DsgValue::Vector(v) => format!("({}, {}, {})", v[0], v[1], v[2]),
        DsgValue::Pointer(None) => "null".into(),
        DsgValue::Pointer(Some(p)) => {
            if let Some(n) = names.persos.get(p) {
                format!("{n:?}")
            } else if let Some(n) = names.states.get(p) {
                n.clone()
            } else if ai.behavior_ref(*p).is_some() {
                behavior_name(ai, names, *p)
            } else {
                format!("@{p}")
            }
        }
        DsgValue::Raw(r) => format!("{r:#x}"),
        DsgValue::List { used, slots } => format!("list({used}/{})", slots.len()),
        DsgValue::Array(a) => format!("[{}]", a.iter().map(|v| value_text(names, ai, v)).collect::<Vec<_>>().join(", ")),
    }
}

/// The DSG variables of a mind, one per line.
pub fn dsg_text(names: &Names, ai: &Ai, layout: &DsgLayout, values: &[DsgValue]) -> String {
    let mut out = String::new();
    for (i, (e, v)) in layout.entries.iter().zip(values).enumerate() {
        let _ = writeln!(out, "  {:?}_{i} = {}", e.ty, value_text(names, ai, v));
    }
    out
}
