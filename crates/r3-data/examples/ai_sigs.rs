//! How the scripts use each function / procedure / condition: argument counts and kinds.
//! `cargo run --release -p r3-data --example ai_sigs -- function|procedure|condition`
use std::collections::BTreeMap;
use r3_data::level::{Level, level_names, ai::*};

fn walk(t: &Tree, kind: NodeKind, out: &mut BTreeMap<u32, (usize, BTreeMap<String, usize>)>) {
    if t.node.kind == kind {
        let e = out.entry(t.node.param).or_default();
        e.0 += 1;
        let sig = t.children.iter().map(|c| match c.node.kind {
            NodeKind::DsgVarRef | NodeKind::DsgVar => "var".to_string(),
            NodeKind::Function | NodeKind::Procedure | NodeKind::Condition | NodeKind::Operator | NodeKind::Field | NodeKind::KeyWord => format!("{:?}:{}", c.node.kind, c.node.name().unwrap_or("?")),
            k => format!("{k:?}"),
        }).collect::<Vec<_>>().join(",");
        *e.1.entry(sig).or_default() += 1;
    }
    for c in &t.children { walk(c, kind, out); }
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or("function".into());
    let kind = match which.as_str() { "procedure" => NodeKind::Procedure, "condition" => NodeKind::Condition, _ => NodeKind::Function };
    let dir = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).unwrap();
    let mut out = BTreeMap::new();
    for name in level_names(&dir).unwrap() {
        let level = Level::load(&dir, &name).unwrap();
        let ai = Ai::read(&level).unwrap();
        for m in ai.models.values() {
            for b in m.rules.iter().chain(&m.reflexes) { for s in &b.scripts { for t in s.trees().unwrap() { walk(&t, kind, &mut out); } } }
            for mc in &m.macros { for t in mc.script.trees().unwrap() { walk(&t, kind, &mut out); } }
        }
    }
    for (idx, (n, sigs)) in &out {
        let name = Node { param: *idx, ptr: None, kind, indent: 1 }.name().unwrap_or("?");
        let mut v: Vec<_> = sigs.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let top: Vec<String> = v.iter().take(2).map(|(s, c)| format!("[{s}]x{c}")).collect();
        println!("{idx:4} {name:34} {n:6} {}", top.join("  "));
    }
}
