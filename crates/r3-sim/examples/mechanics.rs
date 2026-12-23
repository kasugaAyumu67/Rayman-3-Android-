//! Prints the mechanics (gravity, inertia…) of the states of a level's characters.
//!
//! `cargo run --release -p r3-sim --example mechanics -- <level> [name filter]`

use r3_data::level::Level;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("usage: mechanics <level> [filter]")?;
    let filter = args.next();
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, &name)?;
    let characters = r3_data::level::character::Characters::read(&level)?;
    let mut seen = std::collections::BTreeMap::new();
    for c in &characters.characters {
        let label = level.scene.nodes[c.node].title();
        if filter.as_ref().is_some_and(|f| !label.contains(f.as_str())) {
            continue;
        }
        for s in c.states.values() {
            if let Some(m) = s.mechanics {
                let key = format!("{m:?}");
                seen.entry(key).or_insert_with(Vec::new).push(label.clone());
            }
        }
    }
    for (m, who) in &seen {
        let mut who = who.clone();
        who.sort();
        who.dedup();
        println!("{m}\n    {} states: {}", who.len(), who.iter().take(6).cloned().collect::<Vec<_>>().join(", "));
    }
    println!("{} distinct", seen.len());
    Ok(())
}
