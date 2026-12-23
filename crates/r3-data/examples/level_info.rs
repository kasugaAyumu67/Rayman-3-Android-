//! Prints a level's header facts and its scene graph:
//! `cargo run -p r3-data --example level_info -- <data folder> <level> [depth]`

use std::path::PathBuf;

use r3_data::level::scene::{NodeId, Scene};
use r3_data::level::Level;

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(dir), Some(name)) = (args.next(), args.next()) else {
        eprintln!("usage: level_info <data folder> <level> [depth]");
        std::process::exit(2);
    };
    let depth: usize = args.next().and_then(|d| d.parse().ok()).unwrap_or(3);
    let level = match Level::load(&PathBuf::from(dir), &name) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{name}: {e}");
            std::process::exit(1);
        }
    };
    let h = &level.header;
    println!("{} ({}), loading screen {:?}", level.name, h.timestamp, h.loading_screen);
    println!("fix: {} levels, first {:?}, {} languages, {} fix textures, {} fix characters", level.fix.levels.len(), level.fix.first_level, level.fix.languages.len(), level.fix.textures.len(), level.fix.characters.len());
    if std::env::var_os("ENTRY_ACTIONS").is_some() {
        for e in &level.fix.entry_actions {
            println!("input {} {:?} {:?}", e.at, e.name, e.name2);
        }
    }
    for l in &level.fix.languages {
        println!("  language {} / {}: {} texts", l.name, l.own_name, l.texts.entries.len());
    }
    println!("textures: {} in all; lightmap {:?}", level.textures().count(), h.lightmap.as_ref().map(|t| &t.name));
    for t in level.header.textures.iter().flatten().take(5) {
        println!("  {} {}x{} mips {} flags {:#x}/{:#x} -> {}", t.name, t.width, t.height, t.mipmaps, t.flags, t.flags_byte, t.archive_path());
    }
    println!("families: {}", level.families.len());
    for f in level.families.iter().take(8) {
        println!("  {:?} states {} lists {} bank {}", f.name, f.states, f.object_lists, f.animation_bank);
    }
    println!("object types: {} / {} / {}", level.object_types.tables[0].len(), level.object_types.tables[1].len(), level.object_types.tables[2].len());
    println!("fix character placements: {}", h.fix_character_placements.len());
    match r3_data::level::geometry::StaticGeometry::read(&level) {
        Ok(geo) => {
            let colors: Vec<[f32; 4]> = geo.instances.iter().filter_map(|i| i.colors.clone()).flatten().collect();
            let n = colors.len().max(1) as f32;
            let mean: Vec<f32> = (0..4).map(|k| colors.iter().map(|c| c[k]).sum::<f32>() / n).collect();
            let full = colors.iter().filter(|c| c[0] >= 1.0 || c[1] >= 1.0 || c[2] >= 1.0).count();
            let mut all: Vec<f32> = colors.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
            all.sort_by(f32::total_cmp);
            let q = |f: f32| all.get(((all.len() as f32 - 1.0) * f) as usize).copied().unwrap_or(0.0);
            println!("baked light rgb quantiles 0/10/50/90/99/100%: {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}", q(0.0), q(0.1), q(0.5), q(0.9), q(0.99), q(1.0));
            println!(
                "geometry: {} instances, {} triangles, {} materials; baked light mean {mean:.2?}, {full} of {} vertices at full",
                geo.instances.len(),
                geo.triangle_count(),
                geo.materials.len(),
                colors.len()
            );
            if let Some((lo, hi)) = geo.bounds() {
                println!("bounds {lo:.0?} .. {hi:.0?}");
            }
            let mut layers = std::collections::BTreeMap::new();
            for m in geo.materials.values() {
                *layers.entry((m.layers.len(), m.is_transparent(), m.layers.iter().map(|l| (l.operation, l.uv_map, l.blend_index)).collect::<Vec<_>>())).or_insert(0) += 1;
            }
            for (k, v) in layers {
                println!("  materials with (layers, transparent, [(op, uv map, blend)]) {k:?}: {v}");
            }
            let mut coefs = std::collections::BTreeMap::new();
            for m in geo.materials.values() {
                let key = format!("ambient {:.2?} diffuse {:.2?} flags {:#x}", m.ambient, m.diffuse, m.flags);
                *coefs.entry(key).or_insert(0) += 1;
            }
            for (k, v) in coefs.iter().take(12) {
                println!("  {v:3} × {k}");
            }
            let blended = geo.meshes.values().filter(|m| m.blend_weights.iter().any(|b| b.is_some())).count();
            println!("  meshes with blend weights: {blended} of {}", geo.meshes.len());
        }
        Err(e) => println!("geometry: {e}"),
    }
    let r = level.scene.roots;
    println!("roots: {r:?}");
    let s = &level.scene;
    let mut shown = std::collections::HashSet::new();
    for root in [r.actual_world, r.dynamic_world, r.inactive_dynamic_world, r.transit_dynamic_world, r.father_sector].into_iter().flatten() {
        if s.nodes[root].parent.is_none() {
            print_tree(s, root, 0, depth, &mut shown);
        }
    }
}

fn print_tree(s: &Scene, id: NodeId, indent: usize, depth: usize, shown: &mut std::collections::HashSet<NodeId>) {
    if !shown.insert(id) {
        return;
    }
    let n = &s.nodes[id];
    let pos = n.transform.map(|t| format!(" at {:.1?}", t.position())).unwrap_or_default();
    println!("{:indent$}{} [{:?} {}] {} children{pos}", "", n.title(), n.kind, n.at, n.children.len(), indent = indent * 2);
    if indent >= depth {
        return;
    }
    for (i, &c) in n.children.iter().enumerate() {
        if i == 12 {
            println!("{:indent$}... {} more", "", n.children.len() - 12, indent = indent * 2 + 2);
            break;
        }
        print_tree(s, c, indent + 1, depth, shown);
    }
}
