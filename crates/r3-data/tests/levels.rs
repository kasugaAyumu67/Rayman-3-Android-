//! Loads every level of an installed copy of the game. Skipped when none is
//! found (set R3_DATA to the data folder to point at one).

use std::path::PathBuf;

use std::collections::HashSet;

use r3_data::cnt::CntArchive;
use r3_data::install;
use r3_data::level::character::Characters;
use r3_data::level::memory::FileId;
use r3_data::level::scene::NodeKind;
use r3_data::level::geometry::StaticGeometry;
use r3_data::level::input::{Binding, Edge};
use r3_data::level::{self, Level, TextureInfo};

fn data() -> Option<PathBuf> {
    std::env::var_os("R3_DATA").map(PathBuf::from).or_else(install::guess)
}

#[test]
fn every_level_loads() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let names = level::level_names(&dir).unwrap();
    // every texture a level names is in one of the texture archives
    let mut archived = HashSet::new();
    for archive in ["tex32_1.cnt", "tex32_2.cnt"] {
        let a = CntArchive::open(dir.join(archive)).unwrap();
        archived.extend(a.entries().iter().map(|e| e.path.to_ascii_lowercase()));
    }
    let mut missing = HashSet::new();
    assert!(names.len() > 40, "level list: {names:?}");
    for name in &names {
        let level = Level::load(&dir, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let scene = &level.scene;
        let world = scene.roots.actual_world.unwrap_or_else(|| panic!("{name}: no actual world"));
        assert_eq!(scene.nodes[world].kind, NodeKind::World, "{name}");
        // the father sector is a world node; the level's sectors are its children
        let father = scene.roots.father_sector.unwrap_or_else(|| panic!("{name}: no father sector"));
        assert!(!scene.nodes[father].children.is_empty(), "{name}: no sectors");
        for &s in &scene.nodes[father].children {
            assert_eq!(scene.nodes[s].kind, NodeKind::Sector, "{name}: child of the father sector");
        }
        // the other roots hang under the actual world
        for root in [scene.roots.dynamic_world, scene.roots.father_sector].into_iter().flatten() {
            assert_eq!(scene.nodes[root].parent, Some(world), "{name}: root not under the actual world");
        }
        for n in &scene.nodes {
            assert!(!matches!(n.kind, NodeKind::Unknown(_)), "{name}: node {} of unknown type {:?}", n.at, n.kind);
        }
        for f in &level.families {
            assert!(f.name.is_some(), "{name}: family {} has no name", f.index);
        }
        let characters = scene.count(NodeKind::Character);
        for t in level.textures() {
            if !archived.contains(&t.archive_path().to_ascii_lowercase()) {
                missing.insert(t.name.clone());
            }
        }
        let geo = StaticGeometry::read(&level).unwrap_or_else(|e| panic!("{name}: geometry: {e}"));
        assert!(!geo.instances.is_empty(), "{name}: no static geometry");
        for m in geo.materials.values() {
            for layer in &m.layers {
                let t = TextureInfo::read(&level.memory, layer.texture).unwrap_or_else(|e| panic!("{name}: material texture: {e}"));
                // a few materials have a 0×0 unnamed texture that the engine fills at runtime
                if t.name.is_empty() {
                    assert_eq!((t.width, t.height), (0, 0), "{name}: unnamed texture with a size");
                } else if !archived.contains(&t.archive_path().to_ascii_lowercase()) {
                    missing.insert(t.name.clone());
                }
            }
        }
        let lit = geo.instances.iter().filter(|i| i.colors.is_some()).count();
        let mut other: Vec<u16> = geo.meshes.values().flat_map(|m| m.other_elements.iter().copied()).collect();
        other.sort();
        other.dedup();
        eprintln!(
            "{name:10} geometry: {:4} instances ({lit:4} lit), {:4} meshes, {:6} triangles, {:4} materials, {} patched, other elements {other:?}",
            geo.instances.len(),
            geo.meshes.len(),
            geo.triangle_count(),
            geo.materials.len(),
            geo.skipped,
        );
        eprintln!(
            "{name:10} {:>8} B lvl, transit {:5}, {:4} nodes ({characters:3} characters, {:4} geometry), {:3} families, {:4} textures, screen {:?}",
            level.memory.len(FileId::Lvl),
            level.memory.has(FileId::Transit),
            scene.nodes.len(),
            scene.count(NodeKind::Ipo) + scene.count(NodeKind::Ipo2),
            level.families.len(),
            level.textures().count(),
            level.header.loading_screen,
        );
    }
    let mut missing: Vec<_> = missing.into_iter().collect();
    missing.sort();
    assert!(missing.is_empty(), "textures not in the archives: {missing:?}");
}

/// Every level's characters read, and each one's current state poses at
/// frame 0 without error.
#[test]
fn the_helicopter_is_the_jump_action_again() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let level = Level::load(&dir, &level::level_names(&dir).unwrap()[0]).unwrap();
    let action = |name: &str| level.fix.entry_actions.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no {name}"));
    let jump = action("Action_Sauter");
    assert_eq!(action("Action_Helico").binding, Some(Binding::Action(jump.at, Edge::Pressed)));
    // jumping is the jump key or the pad's jump button; the key is C
    let key = action("Key_Sauter");
    assert_eq!(key.binding, Some(Binding::Key(46, Edge::Pressed)));
    match &jump.binding {
        Some(Binding::Or(a, _)) => assert_eq!(**a, Binding::Action(key.at, Edge::Pressed)),
        other => panic!("Action_Sauter is {other:?}"),
    }
}

#[test]
fn every_character_poses() {
    let Some(dir) = data().and_then(|d| install::data_dir(&d)) else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let mut posed_total = 0;
    for name in r3_data::level::level_names(&dir).expect("level list") {
        let level = Level::load(&dir, &name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let ch = Characters::read(&level).unwrap_or_else(|e| panic!("{name}: characters: {e}"));
        for c in &ch.characters {
            let Some(anim) = c.state.and_then(|s| c.states.get(&s)).and_then(|s| s.animation) else { continue };
            ch.banks[c.bank]
                .pose(anim as usize, 0.0)
                .unwrap_or_else(|e| panic!("{name}: {}: {e}", level.scene.nodes[c.node].title()));
            posed_total += 1;
        }
    }
    eprintln!("{posed_total} characters posed");
    assert!(posed_total > 1000);
}

/// Morph data of the animations names channels and morph targets; every
/// target is a patch of the very mesh its channel draws, with vertices that
/// exist, and the pose reports the morphs.
#[test]
fn morph_targets_patch_the_mesh_of_their_channel() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let (mut checked, mut posed) = (0, 0);
    for name in level::level_names(&dir).unwrap() {
        let level = Level::load(&dir, &name).unwrap();
        let characters = Characters::read(&level).unwrap();
        for model in &characters.characters {
            let bank = &characters.banks[model.bank];
            for state in model.states.values() {
                let Some(animation) = state.animation.map(|a| a as usize) else { continue };
                let Some(a3d) = bank.a3d.get(animation).filter(|a| a.num_morph_data > 0) else { continue };
                for m in &bank.morphs[a3d.start_morph_data as usize..(a3d.start_morph_data + a3d.num_morph_data) as usize] {
                    let pose = bank.pose(animation, m.frame as f32).unwrap();
                    let channel = pose.channels.iter().find(|c| c.id == m.channel).unwrap_or_else(|| panic!("{name}: morph of channel {} not in animation {animation}", m.channel));
                    let own = channel.object.and_then(|o| model.objects.get(o as usize).copied().flatten()).map(|e| e.mesh);
                    for &(object, _) in &m.targets {
                        // a few targets lie in object lists we don't read; the rest are checked
                        let Some(target) = model.morph_targets.get(&object) else { continue };
                        assert_eq!(Some(target.mesh), own, "{name}: animation {animation}: target {object} patches another mesh");
                        let vertices = characters.meshes[&target.mesh].vertices.len();
                        assert!(target.vertices.iter().all(|(i, _)| (*i as usize) < vertices), "{name}: target {object} has a vertex past the mesh");
                        checked += 1;
                    }
                    posed += pose.channels.iter().map(|c| c.morphs.len()).sum::<usize>();
                }
            }
        }
    }
    assert!(checked > 10_000 && posed > 0, "checked {checked} targets, {posed} posed morphs");
}

#[test]
fn every_levels_collision_geometry_reads_and_stays_inside_its_vertices() {
    let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess) else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let (mut triangles, mut spheres, mut boxes, mut instances) = (0usize, 0usize, 0usize, 0usize);
    let mut with_material = 0usize;
    let mut kinds = std::collections::BTreeMap::<u16, usize>::new();
    for name in r3_data::level::level_names(&dir).unwrap() {
        let level = r3_data::level::Level::load(&dir, &name).unwrap();
        let c = r3_data::level::collision::Collision::read(&level).unwrap_or_else(|e| panic!("{name}: {e}"));
        instances += c.instances.len();
        for (at, m) in &c.meshes {
            for t in &m.triangles {
                assert_eq!(t.triangles.len(), t.normals.len(), "{name}: mesh {at}: normals and triangles differ");
                for tri in &t.triangles {
                    assert!(tri.iter().all(|&i| (i as usize) < m.vertices.len()), "{name}: mesh {at}: triangle outside the vertices");
                }
                for n in &t.normals {
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!((len - 1.0).abs() < 0.05 || len == 0.0, "{name}: mesh {at}: normal of length {len}");
                }
                if t.material.is_some_and(|p| c.materials.contains_key(&p)) {
                    with_material += t.triangles.len();
                }
                triangles += t.triangles.len();
            }
            for s in &m.spheres {
                assert!((s.centre as usize) < m.vertices.len(), "{name}: sphere centre outside");
                spheres += 1;
            }
            for b in &m.boxes {
                assert!((b.min as usize) < m.vertices.len() && (b.max as usize) < m.vertices.len(), "{name}: box corner outside");
                boxes += 1;
            }
        }
        for m in c.materials.values() {
            if let Some(cm) = m.collide {
                *kinds.entry(cm.flags).or_default() += 1;
            }
        }
    }
    eprintln!("{instances} placed meshes: {triangles} triangles ({with_material} with a material), {spheres} spheres, {boxes} boxes; material flags {kinds:?}");
    assert!(triangles > 0);
}

/// Every character's collision set has, for each kind of zone, one
/// activation per state of its family (or none), naming zones that exist.
#[test]
fn zone_activations_follow_the_states_of_the_family() {
    use r3_data::level::collision::{CollSet, ZoneKind};
    let Some(dir) = data().and_then(|d| install::data_dir(&d)) else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let (mut sets, mut switching, mut missing) = (0, 0, 0);
    let mut shapes = std::collections::BTreeMap::new();
    for name in r3_data::level::level_names(&dir).expect("level list") {
        let level = Level::load(&dir, &name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let ch = Characters::read(&level).unwrap_or_else(|e| panic!("{name}: characters: {e}"));
        let mut materials = std::collections::HashMap::new();
        for c in &ch.characters {
            let Some(data) = level.scene.nodes[c.node].data else { continue };
            let Ok(Some(at)) = level.memory.cursor(data.add(0x14)).ptr() else { continue };
            let set = CollSet::read(&level.memory, at, &mut materials).unwrap_or_else(|e| panic!("{name}: {}: {e}", level.scene.nodes[c.node].title()));
            sets += 1;
            for kind in ZoneKind::ALL {
                for z in set.zones(kind) {
                    *shapes.entry((kind as usize, "spheres")).or_insert(0) += z.spheres.len();
                    *shapes.entry((kind as usize, "boxes")).or_insert(0) += z.boxes.len();
                    *shapes.entry((kind as usize, "triangles")).or_insert(0) += z.triangle_count();
                }
                let zones = set.zones(kind).len();
                let list = &set.activations[kind as usize];
                assert!(list.is_empty() || list.len() == c.states.len(), "{name}: {}: {kind:?} has {} activations for {} states", level.scene.nodes[c.node].title(), list.len(), c.states.len());
                // a few name zones that aren't there (the camera's detection
                // zone, the third of Globox's bodies); the engine finds none
                for on in list.iter().chain(std::iter::once(&set.initial[kind as usize])) {
                    missing += on.iter().filter(|&&z| z as usize >= zones).count();
                }
                if list.iter().any(|on| on != &list[0]) {
                    switching += 1;
                }
            }
        }
    }
    eprintln!("{sets} collision sets, {switching} zone lists that change with the state, {missing} zones named that aren't there; shapes by kind {shapes:?}");
    assert!(sets > 1000 && switching > 0 && missing < sets / 4);
}

#[test]
fn sphere_mapped_gem_and_chrome_materials_use_uv_map_4() {
    let Some(dir) = data().and_then(|d| install::data_dir(&d)) else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let mut gem_hits = 0usize;
    let mut chrome_hits = 0usize;
    for lvl_name in ["wood_11", "flash_10", "wood_10"] {
        let level = Level::load(&dir, lvl_name).unwrap();
        let chars = Characters::read(&level).unwrap();
        for m in chars.materials.values() {
            for l in &m.layers {
                let tname = TextureInfo::read(&level.memory, l.texture)
                    .map(|t| t.archive_path().to_ascii_lowercase())
                    .unwrap_or_default();
                if tname.starts_with("sfx/gold_txy_reflect") || tname == "sfx/gold02_txy_reflect.gf" {
                    assert!(l.is_sphere_mapped(), "{lvl_name} {tname} must have uv_map == 4");
                    gem_hits += 1;
                }
            }
        }
        let geo = StaticGeometry::read(&level).unwrap();
        for m in geo.materials.values() {
            for l in &m.layers {
                if l.is_sphere_mapped() {
                    chrome_hits += 1;
                }
            }
        }
    }
    assert!(gem_hits >= 9, "expected yellow/red/green gem & crown sphere-mapped materials (got {gem_hits})");
    assert!(chrome_hits >= 3, "expected static chrome sphere-mapped materials (got {chrome_hits})");
}
