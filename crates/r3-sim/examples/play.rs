//! Plays a level without a window and traces the main character: where it
//! is, its speed, its state and what it touches, with the stick and buttons
//! held as given.
//!
//! `cargo run --release -p r3-sim --example play -- <level> [seconds] [stick x,y] [Action_Name...]`
//!
//! The stick is camera-relative in the game; here forward is the
//! character's own facing at the start.
//!
//! Environment: `EVERY=n` prints every n ticks (15), `MIND=1` adds the
//! behaviours, `STATES=1` prints every change of state and of the
//! sub-animations playing, `NEAR=<name>` puts the main character next to
//! that character (`NEAR_DIST` metres along +X, 1.5; facing it with
//! `FACE=1`) once it stands (at 5 s, or `NEAR_AT` seconds) and traces
//! that one too and the characters it generates (`NEW=1` traces those
//! without `NEAR`), with the effects' squares; `TRACE=a,b` traces those
//! characters too; `VARS=3,17` adds those
//! variables of the traced characters (`MAIN_VARS` of the main
//! character). `HURT=n` takes n from the health the global character
//! keeps for the HUD (its `Int_60`) at that moment. `ZONES=1` prints the
//! zone tests (ZDD, ZDE) that find a touch, once while it lasts.
//! `INPUT="2.5:stick=0,0 3:+Action_Sauter 3.4:-Action_Sauter"` changes
//! the stick and presses (`+`) or lets go of (`-`) buttons at those
//! seconds, after the ones given as arguments. A button is named by an
//! input action and pressed with the key the game binds to it.
use std::sync::Arc;

use r3_data::level::ai::Ai;
use r3_data::level::character::Characters;
use r3_data::level::Level;
use r3_sim::World;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args.first().ok_or("usage: play <level> [seconds] [stick x,y] [Action_...]")?;
    let seconds: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4.0);
    let stick: [f32; 2] = args
        .get(2)
        .and_then(|s| {
            let (x, y) = s.split_once(',')?;
            Some([x.parse().ok()?, y.parse().ok()?])
        })
        .unwrap_or([0.0, 0.0]);
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, name)?;
    let ai = Arc::new(Ai::read(&level)?);
    let characters = Characters::read(&level)?;
    let mut world = World::new(&level, ai, &characters);
    let me = world.main_actor.ok_or("no main character")?;
    println!("{} collision triangles; {} has a body: {:?}", world.collision.triangle_count(), world.actors[me].name, world.actors[me].body.as_ref().map(|b| b.spheres[0]));
    let facing = world.actors[me].sighting();
    let right = glam::Vec3::new(-facing.y, facing.x, 0.0) * -1.0;
    world.input.stick = stick;
    world.input.world_stick = (facing * stick[1] + right * stick[0]).clamp_length_max(1.0);
    println!("stick {stick:?} points along {:.3} in the world", world.input.world_stick);
    // buttons by the name of an action: the key the game binds it to
    let key = |w: &World, name: &str| w.controls.key_for(name).ok_or(format!("no key validates {name}"));
    let buttons: std::collections::HashSet<u16> = args.iter().skip(3).map(|b| key(&world, b)).collect::<Result<_, _>>()?;
    let ticks = (seconds * 60.0) as usize;
    let every: usize = std::env::var("EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    let near = std::env::var("NEAR").ok().map(|n| world.actors.iter().position(|a| a.name == n).ok_or(format!("no character named {n}")));
    let near = near.transpose()?;
    let mut traced: Vec<usize> = near.into_iter().collect();
    for name in std::env::var("TRACE").unwrap_or_default().split(',').filter(|n| !n.is_empty()) {
        traced.push(world.actors.iter().position(|a| a.name == name).ok_or(format!("no character named {name}"))?);
    }
    let near_at = std::env::var("NEAR_AT").ok().and_then(|s| s.parse::<f32>().ok()).map_or(300, |s| (s * 60.0) as usize);
    // (tick, stick or button change)
    let schedule: Vec<(usize, String)> = std::env::var("INPUT")
        .unwrap_or_default()
        .split_whitespace()
        .map(|e| {
            let (at, what) = e.split_once(':').ok_or(format!("{e}: expected seconds:change"))?;
            Ok(((at.parse::<f32>().map_err(|_| format!("{e}: bad time"))? * 60.0) as usize, what.to_owned()))
        })
        .collect::<Result<_, String>>()?;
    let hit_points = |w: &World| (w.actors[me].hit_points, w.actors[me].hit_points_max);
    let global = world.actors.iter().position(|a| a.name == "global");
    let health = |w: &World| global.and_then(|g| w.actors[g].mind.as_ref()).and_then(|m| m.vars.get(60).cloned());
    println!("hit points {:?}", hit_points(&world));
    if std::env::var_os("ZONES").is_some() {
        world.touches = Some(Vec::new());
    }
    let mut last_touches: Vec<(usize, String, Option<usize>, Option<usize>)> = Vec::new();
    for tick in 0..ticks {
        // buttons go down half a second in, once the character has landed
        if tick == 30 {
            world.input.keys = buttons.clone();
        }
        for (_, what) in schedule.iter().filter(|(at, _)| *at == tick) {
            if let Some(s) = what.strip_prefix("stick=") {
                let (x, y) = s.split_once(',').ok_or("stick=x,y")?;
                let stick = [x.parse::<f32>()?, y.parse::<f32>()?];
                let facing = world.actors[me].sighting();
                let right = glam::Vec3::new(facing.y, -facing.x, 0.0);
                world.input.stick = stick;
                world.input.world_stick = (facing * stick[1] + right * stick[0]).clamp_length_max(1.0);
            } else if let Some(b) = what.strip_prefix('+') {
                let k = key(&world, b)?;
                world.input.keys.insert(k);
            } else if let Some(b) = what.strip_prefix('-') {
                let k = key(&world, b)?;
                world.input.keys.remove(&k);
            }
            println!("{:5.2}s input {what}", tick as f32 / 60.0);
        }
        let state_before = world.actors[me].state;
        if let Some(n) = near.filter(|_| tick == near_at) {
            let away: f32 = std::env::var("NEAR_DIST").ok().and_then(|s| s.parse().ok()).unwrap_or(1.5);
            let at = world.actors[n].position() + glam::Vec3::new(away, 0.0, 0.0);
            world.actors[me].set_position(at);
            if std::env::var_os("FACE").is_some() {
                world.actors[me].face(-glam::Vec3::X);
            }
            println!("put next to {} at {at:.2}", world.actors[n].name);
            let hurt: i32 = std::env::var("HURT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            if let Some(g) = global.filter(|_| hurt > 0) {
                let health = &mut world.actors[g].mind.as_mut().ok_or("global has no mind")?.vars[60];
                *health = r3_sim::Value::Int(health.int() - hurt);
                println!("health lowered to {health:?}");
            }
        }
        if tick == near_at {
            if let Ok(coords) = std::env::var("AT") {
                let parts: Vec<f32> = coords.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                if parts.len() >= 3 {
                    let at = glam::Vec3::new(parts[0], parts[1], parts[2]);
                    world.actors[me].set_position(at);
                    world.actors[me].speed = glam::Vec3::ZERO;
                    if parts.len() >= 5 {
                        world.actors[me].face(glam::Vec3::new(parts[3], parts[4], 0.0));
                    }
                    println!("put main character at {at:.2}");
                }
            }
        }
        let before = hit_points(&world);
        let health_before = health(&world);
        let count = world.actors.len();
        let subs_before: Vec<u32> = world.actors[me].sub_anims.iter().map(|s| s.index).collect();
        world.step(1.0 / 60.0);
        let subs: Vec<u32> = world.actors[me].sub_anims.iter().map(|s| s.index).collect();
        // each touch once while it lasts
        if let Some(log) = world.touches.as_mut() {
            let now: Vec<_> = std::mem::take(log);
            for t in now.iter().filter(|t| !last_touches.contains(t)) {
                let name = |a: Option<usize>| a.map_or("?".to_owned(), |a| world.actors[a].name.clone());
                println!("{:5.2}s {} asks {}: {} touches {}", (tick + 1) as f32 / 60.0, world.actors[t.0].name, t.1, name(t.2), name(t.3));
            }
            last_touches = now;
        }
        if std::env::var_os("STATES").is_some() && subs != subs_before {
            println!("{:5.2}s sub-animations {subs_before:?} -> {subs:?}", (tick + 1) as f32 / 60.0);
        }
        if std::env::var_os("STATES").is_some() && world.actors[me].state != state_before {
            println!("{:5.2}s state {:?} -> {:?} (animation {:?}, frame {:.1})", (tick + 1) as f32 / 60.0, state_before, world.actors[me].state, world.actors[me].state.and_then(|s| world.state_info(s)).and_then(|i| i.animation), world.actors[me].frame);
            if let Some(b) = world.actors[me].blend {
                println!("       blending from animation {} frame {:.1} over {} frames", b.animation, b.frame, b.frames);
            }
        }
        if hit_points(&world) != before {
            println!("{:5.2}s hit points {before:?} -> {:?}", (tick + 1) as f32 / 60.0, hit_points(&world));
        }
        if health(&world) != health_before {
            println!("{:5.2}s health {health_before:?} -> {:?}", (tick + 1) as f32 / 60.0, health(&world));
        }
        if world.actors.len() != count {
            println!("{:5.2}s {} new characters: {:?}", (tick + 1) as f32 / 60.0, world.actors.len() - count, world.actors[count..].iter().map(|a| a.name.clone()).collect::<Vec<_>>());
            if near.is_some() || std::env::var_os("NEW").is_some() {
                traced.extend(count..world.actors.len());
            }
        }
        for &n in traced.iter().filter(|_| tick + 10 >= near_at && tick % every == 0) {
            println!("       {}: {} active {} awake {} (always {}, too_far {:.0}) bits {:#x} at {:.2} state {:?} spo {:#x} visible {} hit points {}", world.actors[n].name, world.describe(n), world.actors[n].active, world.awake(n), world.actors[n].always_active, world.actors[n].too_far, world.actors[n].custom_bits, world.actors[n].position(), world.actors[n].state, world.actors[n].spo_flags, world.actors[n].visible(), world.actors[n].hit_points);
            if let (Some(mind), Ok(list)) = (world.actors[n].mind.as_ref(), std::env::var("VARS")) {
                let shown: Vec<String> = list.split(',').filter_map(|i| i.trim().parse::<usize>().ok()).map(|i| format!("{i}={:?}", mind.vars.get(i))).collect();
                println!("         sighting {:.2} speed {:.2} {}", world.actors[n].sighting(), world.actors[n].speed, shown.join(" "));
            }
        }
        if std::env::var_os("CAM").is_some() && tick % every == 0 {
            let l1 = &world.camera.layers[1];
            println!(
                "       cam: cinemascope={} updated={} pos={:.2} tgt={:.2} forced_pos={:?} forced_tgt={:?} flags={:#x}",
                world.cinemascope, world.camera.updated, world.camera.position, world.camera.target, l1.forced_position, l1.forced_target, l1.flags
            );
        }
        if let (Some(mind), Ok(list)) = (world.actors[me].mind.as_ref(), std::env::var("MAIN_VARS")) {
            if tick % every == 0 {
                let shown: Vec<String> = list.split(',').filter_map(|i| i.trim().parse::<usize>().ok()).map(|i| format!("{i}={:?}", mind.vars.get(i))).collect();
                println!("{:5.2}s main: sighting {:.2} {}", (tick + 1) as f32 / 60.0, world.actors[me].sighting(), shown.join(" "));
            }
        }
        if !traced.is_empty() && tick % every == 0 {
            let sprites = world.effects.sprites();
            if !sprites.is_empty() {
                let materials: std::collections::BTreeSet<_> = sprites.iter().map(|s| s.material.map(|m| format!("{m:?}"))).collect();
                println!("       effects: {} squares, materials {materials:?}", sprites.len());
            }
        }
        if tick % every == 0 || tick == ticks - 1 {
            let a = &world.actors[me];
            let r = &a.motion.report;
            println!(
                "{:5.2}s at {:7.2} {:7.2} {:7.2} speed {:6.2} {:6.2} {:6.2} state {:?} ground {} wall {} water {}",
                (tick + 1) as f32 / 60.0,
                a.position().x,
                a.position().y,
                a.position().z,
                a.speed.x,
                a.speed.y,
                a.speed.z,
                a.state,
                r.ground.is_some(),
                r.wall.is_some(),
                r.water.is_some()
            );
            if std::env::var_os("MIND").is_some() {
                println!("       {} · custom bits {:#x}", world.describe(me), world.actors[me].custom_bits);
            }
        }
    }
    let mut missing: Vec<_> = world.unimplemented.iter().collect();
    missing.sort_by(|a, b| b.1.cmp(a.1));
    println!("most asked for and not simulated: {:?}", missing.iter().take(std::env::var("MISSING").ok().and_then(|n| n.parse().ok()).unwrap_or(12)).map(|((k, n), c)| format!("{k} {n} {c}")).collect::<Vec<_>>());
    println!("effects launched and not done (kind: times): {:?}", world.effects.missed);
    Ok(())
}
