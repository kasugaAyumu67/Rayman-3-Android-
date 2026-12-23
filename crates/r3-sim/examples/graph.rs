//! Prints a waypoint graph: its nodes in list order, with the waypoint's
//! place, the node's kind and its arcs (to, capabilities, weight):
//! `cargo run --release -p r3-sim --example graph -- <level> <graph address, e.g. lvl:0x3023c0>`
use std::sync::Arc;

use r3_data::level::ai::Ai;
use r3_data::level::character::Characters;
use r3_data::level::Level;
use r3_sim::World;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(name), Some(at)) = (args.first(), args.get(1)) else { return Err("usage: graph <level> <graph address>".into()) };
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, name)?;
    let ai = Arc::new(Ai::read(&level)?);
    let characters = Characters::read(&level)?;
    let world = World::new(&level, ai, &characters);
    let (p, g) = world.graphs.iter().find(|(p, _)| p.to_string() == *at).ok_or(format!("no graph at {at}"))?;
    println!("graph {p}: {} nodes", g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let place = n.waypoint.and_then(|w| world.waypoints.get(&w)).map(|w| w.position);
        let arcs: Vec<String> = n.arcs.iter().map(|a| format!("->{} caps {:#x} w {}", a.to, a.capabilities, a.weight)).collect();
        println!("{i:3} wp {:?} at {place:.2?} kind {:#x} (start {:#x}) {}", n.waypoint, n.kind, n.initial_kind, arcs.join(", "));
    }
    Ok(())
}
