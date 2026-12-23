//! Runs a level's scripts without a window and reports what they did and what the
//! simulation does not do yet:
//! `cargo run --release -p r3-sim --example run_level -- <level> [seconds] [--actors]`
use std::sync::Arc;
use std::time::Instant;

use r3_data::level::ai::Ai;
use r3_data::level::character::Characters;
use r3_data::level::Level;
use r3_sim::World;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(name) = args.first() else {
        eprintln!("usage: run_level <level> [seconds] [--actors]");
        std::process::exit(2);
    };
    let seconds: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20.0);
    let dir = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).expect("no game install found (set R3_DATA)");
    if name == "all" {
        // every level, summed: what the game's scripts ask for most across the game
        let mut total = std::collections::HashMap::<(&str, &str), u64>::new();
        for level_name in r3_data::level::level_names(&dir).unwrap() {
            let level = Level::load(&dir, &level_name).unwrap();
            let ai = Arc::new(Ai::read(&level).unwrap());
            let characters = Characters::read(&level).unwrap();
            let mut world = World::new(&level, ai, &characters);
            for _ in 0..(seconds * 60.0) as usize {
                world.step(1.0 / 60.0);
            }
            for (k, n) in &world.unimplemented {
                *total.entry(*k).or_default() += n;
            }
        }
        let mut total: Vec<_> = total.into_iter().collect();
        total.sort_by(|a, b| b.1.cmp(&a.1));
        println!("{} things not simulated yet in all levels:", total.len());
        for ((kind, what), n) in &total {
            println!("  {n:9} {kind} {what}");
        }
        return;
    }
    let level = Level::load(&dir, name).unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);
    if let Some(at) = args.iter().position(|a| a == "--rayman").and_then(|i| args.get(i + 1)) {
        let v: Vec<f32> = at.split(',').filter_map(|n| n.parse().ok()).collect();
        if let (Some(a), [x, y, z]) = (world.main_actor, v.as_slice()) {
            world.actors[a].set_position(glam::Vec3::new(*x, *y, *z));
        }
    }
    let before: Vec<_> = world.actors.iter().map(|a| (a.mind.as_ref().and_then(|m| m.rule), a.state)).collect();
    let watch = args.iter().position(|a| a == "--watch").and_then(|i| args.get(i + 1)).and_then(|n| world.find(n));
    let started = Instant::now();
    let ticks = (seconds * 60.0) as usize;
    let mut last = String::new();
    for tick in 0..ticks {
        world.step(1.0 / 60.0);
        if let Some(a) = watch {
            let actor = &world.actors[a];
            let state = actor.state.and_then(|s| world.ai().behavior_ref(s)).map(|_| "?".to_string());
            let now = format!("{} state {:?} frame {:.0}", world.describe(a), actor.state.map(|s| s.to_string()), actor.frame.floor());
            let _ = state;
            if now.split(" frame").next() != last.split(" frame").next() {
                println!("{:6.2}s {now}", tick as f32 / 60.0);
            }
            last = now;
        }
    }
    let took = started.elapsed();
    let with_mind = world.actors.iter().filter(|a| a.mind.is_some()).count();
    let moved_rule = world.actors.iter().zip(&before).filter(|(a, b)| a.mind.as_ref().and_then(|m| m.rule) != b.0).count();
    let moved_state = world.actors.iter().zip(&before).filter(|(a, b)| a.state != b.1).count();
    println!("{name}: {} actors, {with_mind} with a mind; {ticks} ticks in {took:?} ({:.1} µs a tick)", world.actors.len(), took.as_micros() as f64 / ticks as f64);
    println!("{moved_rule} minds in another rule, {moved_state} characters in another state");
    let mut missing: Vec<_> = world.unimplemented.iter().map(|((kind, name), n)| (format!("{kind} {name}"), n)).collect();
    missing.sort_by(|a, b| b.1.cmp(a.1));
    println!("{} things not simulated yet:", missing.len());
    for (what, n) in missing.iter().take(60) {
        println!("  {n:8} {what}");
    }
    let moved: Vec<_> = world.spos.iter().filter(|s| s.version > 0).collect();
    println!("{} of {} scripted objects changed", moved.len(), world.spos.len());
    if args.iter().any(|a| a == "--objects") {
        for s in &moved {
            let (from, to) = (s.rest.w_axis.truncate(), s.world.w_axis.truncate());
            println!("  object at ({:.1}, {:.1}, {:.1}) now at ({:.1}, {:.1}, {:.1}){}", from.x, from.y, from.z, to.x, to.y, to.z, if s.visible() { "" } else { "  hidden" });
        }
    }
    if args.iter().any(|a| a == "--actors") {
        for a in 0..world.actors.len() {
            if world.actors[a].mind.is_some() {
                let p = world.actors[a].position();
                println!("{}  at ({:.1}, {:.1}, {:.1}){}", world.describe(a), p.x, p.y, p.z, if world.actors[a].active { "" } else { "  (in the pool)" });
            }
        }
    }
}
