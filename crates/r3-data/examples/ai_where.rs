//! Shows where scripts use a function, procedure or condition, in context:
//! `cargo run --release -p r3-data --example ai_where -- function 226 [count]`
use r3_data::level::ai::*;
use r3_data::level::ai_text::{Names, Printer};
use r3_data::level::{level_names, Level};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kind = match args.first().map(String::as_str) {
        Some("procedure") => NodeKind::Procedure,
        Some("condition") => NodeKind::Condition,
        Some("function") => NodeKind::Function,
        _ => {
            eprintln!("usage: ai_where function|procedure|condition <index> [count]");
            std::process::exit(2);
        }
    };
    let index: u32 = args.get(1).and_then(|a| a.parse().ok()).expect("an index");
    let count: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(4);
    let dir = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).expect("no game install found (set R3_DATA)");
    let mut shown = 0;
    let mut seen = std::collections::HashSet::new();
    for name in level_names(&dir).unwrap() {
        let level = Level::load(&dir, &name).unwrap();
        let ai = Ai::read(&level).unwrap();
        let names = Names::new(&level, &ai);
        for m in ai.models.values() {
            let printer = Printer { ai: &ai, names: &names, dsg: Some(&m.dsg) };
            for s in m.rules.iter().chain(&m.reflexes).flat_map(|b| &b.scripts).chain(m.macros.iter().map(|m| &m.script)) {
                if !s.nodes.iter().any(|n| n.kind == kind && n.param == index) {
                    continue;
                }
                let text = printer.script(s);
                let lines: Vec<_> = text.lines().collect();
                let needle = Node { param: index, ptr: None, kind, indent: 1 }.name().map(|n| format!("{n}(")).unwrap_or_default();
                for (i, line) in lines.iter().enumerate() {
                    if line.contains(&needle) && shown < count && seen.insert(line.trim().to_string()) {
                        println!("{name} {}:\n{}\n", names.model(m.at), lines[i.saturating_sub(3)..(i + 3).min(lines.len())].join("\n"));
                        shown += 1;
                    }
                }
            }
        }
        if shown >= count {
            break;
        }
    }
}
