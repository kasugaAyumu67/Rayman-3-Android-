use std::collections::BTreeMap;
use r3_data::level::{Level, level_names, ai::*};
fn main() {
    let dir = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).expect("no installed game found (set R3_DATA)");
    let only: Vec<String> = std::env::args().skip(1).collect();
    let mut kinds = BTreeMap::<String, usize>::new();
    let mut names = BTreeMap::<String, usize>::new();
    let (mut models, mut minds, mut scripts, mut nodes) = (0, 0, 0, 0);
    for name in level_names(&dir).unwrap() {
        if !only.is_empty() && !only.contains(&name) { continue }
        let level = Level::load(&dir, &name).unwrap();
        let ai = match Ai::read(&level) { Ok(a) => a, Err(e) => { println!("{name}: {e}"); continue } };
        models += ai.models.len(); minds += ai.minds.len();
        let mut n_scripts = 0; let mut n_nodes = 0;
        let mut visit = |s: &Script| { n_scripts += 1; n_nodes += s.nodes.len();
            for n in &s.nodes { *kinds.entry(format!("{:?}", n.kind)).or_default() += 1;
                if let Some(nm) = n.name() { *names.entry(format!("{:?}:{nm}", n.kind)).or_default() += 1; }
                else if n.name().is_none() && matches!(n.kind, NodeKind::Procedure|NodeKind::Function|NodeKind::Condition|NodeKind::Operator|NodeKind::KeyWord|NodeKind::Field|NodeKind::MetaAction) { *names.entry(format!("{:?}:UNKNOWN{}", n.kind, n.param)).or_default() += 1; } }
            if let Err(e) = s.trees() { println!("{name}: {e}") }
            if s.end != Some(NodeKind::EndTree) { println!("{name}: script ends with {:?}", s.end) } };
        for m in ai.models.values() { for b in m.rules.iter().chain(&m.reflexes) { for s in &b.scripts { visit(s) } if let Some(s) = &b.schedule { visit(s) } } for mc in &m.macros { visit(&mc.script) } }
        scripts += n_scripts; nodes += n_nodes;
        println!("{name:12} models {:3} minds {:4} scripts {:5} nodes {:7}", ai.models.len(), ai.minds.len(), n_scripts, n_nodes);
    }
    println!("TOTAL models {models} minds {minds} scripts {scripts} nodes {nodes}");
    println!("{kinds:#?}");
    let mut v: Vec<_> = names.into_iter().collect(); v.sort_by(|a,b| b.1.cmp(&a.1));
    std::fs::write(std::env::temp_dir().join("ai_names_freq.txt"), v.iter().map(|(k,c)| format!("{c:7} {k}\n")).collect::<String>()).unwrap();
}
