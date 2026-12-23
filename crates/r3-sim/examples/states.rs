//! Prints the states (actions) of a character: animation, length, speed,
//! the state that follows, custom bits, mechanics, transitions and
//! prohibited states.
//!
//! `cargo run --release -p r3-sim --example states -- <level> <character name>`

use r3_data::level::Level;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("usage: states <level> <character>")?;
    let who = args.next().ok_or("usage: states <level> <character>")?;
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, &name)?;
    let characters = r3_data::level::character::Characters::read(&level)?;
    let c = characters.characters.iter().find(|c| level.scene.nodes[c.node].title().contains(who.as_str())).ok_or("no such character")?;
    let bank = &characters.banks[c.bank];
    // the scripts' names for states: their place in the family's list
    let mut index = std::collections::HashMap::new();
    for family in &level.families {
        let list = level.memory.cursor(family.at.add(0x10)).list()?;
        let mut at = list.head;
        for i in 0..list.count {
            let Some(s) = at else { break };
            index.insert(s, i);
            at = level.memory.cursor(s).ptr()?;
        }
    }
    let mut states: Vec<_> = c.states.values().collect();
    states.sort_by_key(|s| index.get(&s.at).copied().unwrap_or(u32::MAX));
    println!("{}: {} states, starts in {:?}", level.scene.nodes[c.node].title(), states.len(), c.state);
    for s in states {
        let frames = s.animation.and_then(|a| bank.frames(a as usize));
        let mechanics = s.mechanics.map(|m| format!("mech {} {:#x} g {}", m.kind, m.flags, m.gravity)).unwrap_or_default();
        let user: Vec<_> = s.events.iter().filter_map(|e| Some((e.user_event()?, e.frame))).collect();
        println!(
            "state{} {:?} anim {:?} frames {:?} @{} next {:?} bits {:#04x} {mechanics}{}{}{}",
            index.get(&s.at).map_or("?".into(), |i| i.to_string()),
            s.at,
            s.animation,
            frames,
            s.speed,
            s.next,
            s.custom_bits,
            if s.transitions.is_empty() { String::new() } else { format!(" transitions {:?}", s.transitions.iter().map(|t| (t.target, t.via, t.linking)).collect::<Vec<_>>()) },
            if s.prohibited.is_empty() { String::new() } else { format!(" prohibited {:?}", s.prohibited) },
            if user.is_empty() { String::new() } else { format!(" user events (event, frame) {user:?}") },
        );
    }
    Ok(())
}
