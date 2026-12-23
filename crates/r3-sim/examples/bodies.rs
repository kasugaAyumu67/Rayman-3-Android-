//! What the characters of a level collide with: the movement zones (ZDM) of
//! their collision sets. With a character's name it lists its spheres.
//!
//! `cargo run --release -p r3-sim --example bodies -- <level> [character]`
use std::collections::BTreeMap;

use r3_data::level::collision::CollSet;
use r3_data::level::Level;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("usage: bodies <level> [character]")?;
    let only = args.next();
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, &name)?;
    let mut materials = Default::default();
    let mut shapes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for node in &level.scene.nodes {
        if node.character.is_none() {
            continue;
        }
        let title = node.title();
        if only.as_ref().is_some_and(|o| !o.eq_ignore_ascii_case(&title)) {
            continue;
        }
        let Some(data) = node.data else { continue };
        let Some(set) = level.memory.cursor(data.add(0x14)).ptr()? else { continue };
        let set = CollSet::read(&level.memory, set, &mut materials)?;
        let describe = |zones: &[r3_data::level::collision::Mesh]| {
            let mut kinds = BTreeMap::new();
            for z in zones {
                *kinds.entry(format!("{}s{}t{}b", z.spheres.len(), z.triangle_count(), z.boxes.len())).or_insert(0) += 1;
            }
            kinds.into_iter().map(|(k, n)| format!("{n}×[{k}]")).collect::<Vec<_>>().join(" ")
        };
        let key = format!("zdm {} | zde {} | zdd {}", describe(&set.zdm), describe(&set.zde), describe(&set.zdd));
        shapes.entry(key).or_default().push(title.clone());
        if only.is_some() {
            for (i, z) in set.zdm.iter().enumerate() {
                for s in &z.spheres {
                    let flags = s.material.and_then(|p| materials.get(&p)).map_or(0, |m| m.flags());
                    println!("zdm {i}: sphere radius {} at {:?} flags {flags:#06x}", s.radius, z.vertices.get(s.centre as usize));
                }
                for t in &z.boxes {
                    println!("zdm {i}: box {:?} to {:?}", z.vertices.get(t.min as usize), z.vertices.get(t.max as usize));
                }
                if z.triangle_count() > 0 {
                    println!("zdm {i}: {} triangles", z.triangle_count());
                }
            }
        }
    }
    for (shape, who) in &shapes {
        println!("{:3} × {shape}  e.g. {}", who.len(), who.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
    }
    Ok(())
}
