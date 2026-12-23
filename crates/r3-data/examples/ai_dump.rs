//! Prints the AI of a level's characters as pseudo-code:
//! `cargo run -p r3-data --example ai_dump -- <level> <character or model name> [all]`
//! Lists the characters with a mind when no name is given.

use r3_data::level::ai::Ai;
use r3_data::level::ai_text::{behavior_name, dsg_text, Names, Printer};
use r3_data::level::Level;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(level_name) = args.first() else {
        eprintln!("usage: ai_dump <level> [name] [all]");
        std::process::exit(2);
    };
    let dir = r3_data::install::guess().and_then(|d| r3_data::install::data_dir(&d)).expect("no game install found (set R3_DATA)");
    let level = Level::load(&dir, level_name).unwrap();
    let ai = Ai::read(&level).unwrap();
    let names = Names::new(&level, &ai);
    let Some(want) = args.get(1) else {
        for m in &ai.minds {
            let n = &level.scene.nodes[m.node];
            println!("{:30} model {:24} rule {:?}", n.title(), names.model(m.model), m.rule.map(|r| behavior_name(&ai, &names, r)));
        }
        return;
    };
    let all = args.get(2).is_some_and(|a| a == "all");
    let mut shown_models = std::collections::HashSet::new();
    for m in &ai.minds {
        let node = &level.scene.nodes[m.node];
        let c = node.character.as_ref().unwrap();
        if ![&c.instance, &c.model, &c.family].iter().any(|n| n.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(want))) {
            continue;
        }
        let model = ai.model(m.model).unwrap();
        println!("== {} (model {}) starts in {:?} / {:?}", node.title(), names.model(m.model), m.rule.map(|r| behavior_name(&ai, &names, r)), m.reflex.map(|r| behavior_name(&ai, &names, r)));
        println!("DSG variables:\n{}", dsg_text(&names, &ai, &model.dsg, &m.values));
        if !shown_models.insert(m.model) {
            continue;
        }
        let printer = Printer { ai: &ai, names: &names, dsg: Some(&model.dsg) };
        let wanted = |at| all || Some(at) == m.rule || Some(at) == m.reflex;
        for b in model.rules.iter().chain(&model.reflexes).filter(|b| wanted(b.at)) {
            println!("--- {}", behavior_name(&ai, &names, b.at));
            for (i, s) in b.scripts.iter().enumerate() {
                println!("script {i}:\n{}", printer.script(s));
            }
            if let Some(s) = &b.schedule {
                println!("schedule:\n{}", printer.script(s));
            }
        }
        if all {
            for mc in &model.macros {
                println!("--- macro@{}\n{}", mc.at, printer.script(&mc.script));
            }
        }
    }
}
