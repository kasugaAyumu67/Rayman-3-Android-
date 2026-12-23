//! Runs the scripts of every level of an installed copy of the game for a
//! while. Skipped when none is found (set R3_DATA to the data folder).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use r3_data::install;
use r3_data::level::ai::Ai;
use r3_data::level::character::Characters;
use r3_data::level::{self, Level};
use r3_sim::World;

fn data() -> Option<PathBuf> {
    std::env::var_os("R3_DATA").map(PathBuf::from).or_else(install::guess)
}

#[test]
fn every_levels_scripts_run() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let mut missing: HashMap<String, u64> = HashMap::new();
    let mut changed_rule = 0;
    let mut minds = 0;
    for name in level::level_names(&dir).unwrap() {
        let level = Level::load(&dir, &name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let characters = Characters::read(&level).unwrap();
        let mut world = World::new(&level, ai, &characters);
        let before: Vec<_> = world.actors.iter().map(|a| a.mind.as_ref().and_then(|m| m.rule)).collect();
        for _ in 0..300 {
            world.step(1.0 / 60.0);
        }
        for (a, b) in world.actors.iter().zip(&before) {
            if let Some(m) = &a.mind {
                minds += 1;
                changed_rule += (m.rule != *b) as usize;
            }
        }
        for ((kind, what), n) in &world.unimplemented {
            *missing.entry(format!("{kind} {what}")).or_default() += n;
        }
    }
    let mut missing: Vec<_> = missing.into_iter().collect();
    missing.sort_by(|a, b| b.1.cmp(&a.1));
    eprintln!("{minds} minds, {changed_rule} of them changed their rule within 5 seconds");
    for (what, n) in missing.iter().take(25) {
        eprintln!("  {n:9} {what}");
    }
    assert!(minds > 1000, "{minds} minds");
    // scripts do get somewhere: a good share of the characters move on from their first rule
    assert!(changed_rule > minds / 10, "only {changed_rule} of {minds} minds changed their rule");
}

#[test]
fn intro_10_exit_triggers_changemap_to_intro_15() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    let level = Level::load(&dir, "intro_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);
    let ray = world.actors.iter().position(|a| a.name == "Rayman").expect("Rayman");

    // Warm up past intro_10's start, then simulate Murfy's exact drop-off
    // (NIN_m_MurfyIntro10.rule[2]: unhide/unfreeze Rayman at 783.68, -439.99,
    // -39.71, kill Murfy, set XAP_ChangeMap_Intro_15 custom bit 33).
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    world.main_actor = Some(ray);
    world.actors[ray].spo_flags &= !0x3;
    world.actors[ray].custom_bits &= !106496u64;
    let pos = glam::Vec3::new(783.68, -439.99, -39.71);
    world.actors[ray].transform.w_axis = pos.extend(1.0);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for a in &mut world.actors {
        if a.name.contains("MurfyIntro10") || a.name.contains("GenFlyIntro_10") {
            a.spo_flags |= 0x3;
            a.custom_bits |= 1 << 16;
        }
    }
    // Wait 0.5s like Murfy rule[2] (IsTimeElapsed(Int_1, 500)) so Rayman lands
    // and leaves rule[0] before XAP_ChangeMap_Intro_15 fires.
    for _ in 0..45 {
        world.step(1.0 / 60.0);
    }
    let cm = world.actors.iter().position(|a| a.name == "XAP_ChangeMap_Intro_15").expect("XAP_ChangeMap_Intro_15");
    if let Some((gi, g)) = world.actors.iter().enumerate().find(|(_, a)| a.name == "YAM_GenGratificator_I1") {
        eprintln!("Grat idx={gi} pos={:?} too_far={} always={} awake={} bits={:#x} spo={:#x}", g.position(), g.too_far, g.always_active, world.awake(gi), g.custom_bits, g.spo_flags);
    }
    if let Some((gl_i, gl)) = world.actors.iter().enumerate().find(|(_, a)| a.name == "global") {
        eprintln!("global idx={gl_i} awake={} b126={:?}", world.awake(gl_i), gl.mind.as_ref().and_then(|m| m.vars.get(126)));
    }
    world.actors[cm].custom_bits |= 1u64 << 32; // bit 33 (1-based)

    let mut target = None;
    for tick in 0..1800 {
        world.step(1.0 / 60.0);
        if let Some(map) = world.game_flow.take_pending_map() {
            eprintln!("ChangeMap({map:?}) triggered at tick {tick} ({:.2}s)", tick as f32 / 60.0);
            target = Some(map);
            break;
        }
        if tick % 120 == 0 {
            let r = &world.actors[ray];
            let rule_name = r.mind.as_ref().and_then(|m| m.rule).and_then(|p| world.ai().behavior_ref(p)).map(|b| format!("rule[{}]", b.index));
            let t106 = r.mind.as_ref().and_then(|m| m.vars.get(106)).cloned();
            let f195 = r.mind.as_ref().and_then(|m| m.vars.get(195)).cloned();
            let grat = world.actors.iter().find(|a| a.name == "YAM_GenGratificator_I1");
            let g_rule = grat.and_then(|g| g.mind.as_ref()).and_then(|m| m.rule).and_then(|p| world.ai().behavior_ref(p)).map(|b| format!("rule[{}]", b.index));
            let g_bits = grat.map(|g| g.custom_bits);
            eprintln!("t={:.1}s: Rayman pos={:?} rule={:?} Text_106={:?} f195={:?} | Grat rule={:?} bits={:#x?}", tick as f32 / 60.0, r.position(), rule_name, t106, f195, g_rule, g_bits);
        }
    }
    assert!(
        target.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("intro_15")),
        "expected intro_10 exit to request ChangeMap(\"intro_15\"), got {target:?}"
    );
}

#[test]
fn wood_10_ledge_grab_moves_fingers_rigidly_with_palms() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let characters = Characters::read(&level).unwrap();
    let rc = characters.characters.iter().find(|c| level.scene.nodes[c.node].title() == "Rayman").expect("Rayman");
    let bank = &characters.banks[rc.bank];
    let st = rc.states.values().find(|s| s.index == 16).expect("Rayman ledge state 16");
    let pose = bank.pose(st.animation.unwrap() as usize, 0.0).unwrap();

    let id_idx = |id: i16| pose.channels.iter().position(|c| c.id == id).unwrap();
    let base = r3_sim::apply_channel_overrides(glam::Mat4::IDENTITY, &pose, None);
    let palm_l = id_idx(10);
    let finger_l1 = id_idx(4);
    let finger_l2 = id_idx(19);
    let palm_r = id_idx(11);
    let finger_r1 = id_idx(5);
    let finger_r2 = id_idx(20);

    let orig_d_l1 = base[palm_l].w_axis.truncate().distance(base[finger_l1].w_axis.truncate());
    let orig_d_l2 = base[palm_l].w_axis.truncate().distance(base[finger_l2].w_axis.truncate());
    let orig_d_r1 = base[palm_r].w_axis.truncate().distance(base[finger_r1].w_axis.truncate());
    let orig_d_r2 = base[palm_r].w_axis.truncate().distance(base[finger_r2].w_axis.truncate());

    let mut ov = HashMap::new();
    ov.insert(10i16, r3_sim::ChannelOverride { world_position: Some(glam::Vec3::new(3.0, -2.0, 5.0)), propagate: true, ..Default::default() });
    ov.insert(11i16, r3_sim::ChannelOverride { world_position: Some(glam::Vec3::new(-3.0, -2.0, 5.0)), propagate: true, ..Default::default() });
    let moved = r3_sim::apply_channel_overrides(glam::Mat4::IDENTITY, &pose, Some(&ov));

    assert!((moved[palm_l].w_axis.truncate().distance(moved[finger_l1].w_axis.truncate()) - orig_d_l1).abs() < 1e-4);
    assert!((moved[palm_l].w_axis.truncate().distance(moved[finger_l2].w_axis.truncate()) - orig_d_l2).abs() < 1e-4);
    assert!((moved[palm_r].w_axis.truncate().distance(moved[finger_r1].w_axis.truncate()) - orig_d_r1).abs() < 1e-4);
    assert!((moved[palm_r].w_axis.truncate().distance(moved[finger_r2].w_axis.truncate()) - orig_d_r2).abs() < 1e-4);
}

#[test]
fn wood_10_enemies_move_aggro_shoot_and_take_fist_damage() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);

    let ray = world.find("Rayman").unwrap();
    let vb = world.find("BEN_Vanbuyten").unwrap();
    let vb_start = world.actors[vb].position();

    // Wait past wood_10's entry arrival walk so Rayman is in playable control
    for _ in 0..500 {
        world.step(1.0 / 60.0);
    }
    let vb_moved = world.actors[vb].position().distance(vb_start);
    eprintln!("BEN_Vanbuyten patrol displacement in 6s: {vb_moved:.2}u ({}) | Rayman: {}", world.describe(vb), world.describe(ray));
    assert!(vb_moved > 0.5, "Hoodlum should walk along patrol path instead of walking in place (moved {vb_moved:.3}u)");

    // Place Rayman in front of BEN_Vanbuyten and verify lock-on acquires target + reticle LaunchAGO(10005/10033)
    let vb_pos = world.actors[vb].position();
    let ray_pos = vb_pos + glam::Vec3::new(0.0, -8.0, 0.0);
    world.actors[ray].set_position(ray_pos);
    world.actors[ray].face(vb_pos - ray_pos);
    world.sync_camera(ray_pos - (vb_pos - ray_pos).normalize() * 5.0 + glam::Vec3::Z * 2.0, vb_pos - ray_pos);

    let strafe_key = world.controls.key_for("Key_Strafe").expect("Key_Strafe");
    let shoot_key = world.controls.key_for("Key_Tirer").expect("Key_Tirer");
    world.input.keys.insert(strafe_key);
    let mut saw_reticle = false;
    let mut locked = false;
    for _ in 0..60 {
        world.sync_camera(ray_pos - (vb_pos - ray_pos).normalize() * 5.0 + glam::Vec3::Z * 2.0, vb_pos - ray_pos);
        world.step(1.0 / 60.0);
        if world.effects.particles.iter().any(|p| p.kind == 10005 || p.kind == 10033) {
            saw_reticle = true;
        }
        if let Some(m) = &world.actors[ray].mind {
            if m.vars.get(147).and_then(|v| v.ptr()).is_some() {
                locked = true;
            }
        }
    }
    eprintln!(
        "Lock-on test: locked={locked} saw_reticle={saw_reticle} ray={} p147={:?} p152={:?}",
        world.describe(ray),
        world.actors[ray].mind.as_ref().and_then(|m| m.vars.get(147)),
        world.actors[ray].mind.as_ref().and_then(|m| m.vars.get(152))
    );
    assert!(locked, "Holding Key_Strafe facing Hoodlum should lock Rayman onto target (Perso_147)");
    assert!(saw_reticle, "Lock-on should emit reticle billboard effects (LaunchAGO 10005 / 10033)");

    // Test enemy projectile flight directly via GenerateObject + YAM_CagProjectile
    let proj_tmpl = world.find("ALW_CagProjectile_I1").unwrap();
    let proj = world.generate(proj_tmpl, vb_pos + glam::Vec3::Z * 1.5).expect("generate projectile");
    if let Some(m) = world.actors[proj].mind.as_mut() {
        m.vars[0] = r3_sim::Value::Vector((ray_pos - vb_pos).normalize());
        m.vars[2] = r3_sim::Value::Float(14.0);
    }
    let proj_start = world.actors[proj].position();
    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }
    let proj_dist = world.actors[proj].position().distance(proj_start);
    let proj_zde = world.actors[proj].zones.as_ref().map_or(0, |z| z.active_mask(r3_data::level::collision::ZoneKind::Zde));
    eprintln!("Enemy projectile flight in 0.33s: {proj_dist:.2}u, zde={proj_zde:#x}");
    assert!(proj_dist > 2.0, "Enemy projectile should fly instead of sitting still (moved {proj_dist:.3}u)");
    assert!(proj_zde != 0, "Generated enemy projectile should have active ZDE zone");

    // Test player fist (`ALW_Poing_I2`) spawned by Rayman shooting at BEN_Vanbuyten
    let hp_before = world.actors[vb].hit_points;
    let vb_now = world.actors[vb].position();
    world.actors[ray].set_position(vb_now + glam::Vec3::new(0.0, -5.0, 0.0));
    world.actors[ray].face(glam::Vec3::Y);
    world.input.keys.insert(shoot_key);
    for t in 0..60 {
        if t == 8 {
            world.input.keys.remove(&shoot_key);
        }
        world.sync_camera(vb_now + glam::Vec3::new(0.0, -10.0, 2.0), glam::Vec3::Y);
        world.step(1.0 / 60.0);
        if t % 15 == 0 {
            if let Some(fi) = world.actors.iter().position(|a| a.active && !a.template && a.name.contains("Poing")) {
                eprintln!("  t={t}: fist at {:?} (vb at {:?}) zde={:#x} {}", world.actors[fi].position(), world.actors[vb].position(), world.actors[fi].zones.as_ref().map_or(0, |z| z.active_mask(r3_data::level::collision::ZoneKind::Zde)), world.describe(fi));
            }
        }
    }
    let hp_after = world.actors[vb].hit_points;
    eprintln!("Fist hit test: BEN_Vanbuyten HP {hp_before} -> {hp_after} ({})", world.describe(vb));
    assert!(hp_after < hp_before, "Rayman's fist should damage BEN_Vanbuyten ({hp_before} -> {hp_after})");
}

#[test]
fn wood_10_enemy_death_stops_audio_and_black_lum_despawns() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);

    let vb = world.find("BEN_Vanbuyten").unwrap();
    let ray = world.find("Rayman").unwrap();
    // Wait past wood_10's 5s entry cutscene so StdCamer is back in normal play mode
    for _ in 0..360 {
        world.step(1.0 / 60.0);
    }
    let vb_pos = world.actors[vb].position();
    let cam_pos = vb_pos + glam::Vec3::new(0.0, -8.0, 2.5);
    world.actors[ray].set_position(vb_pos + glam::Vec3::new(0.0, -4.0, 0.0));
    world.sync_camera(cam_pos, vb_pos - cam_pos);
    let _ = world.take_sound_commands();

    // Kill BEN_Vanbuyten with lethal collider hit
    world.actors[vb].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 250,
        kind: 0,
        reals: [0.0, 20.0, 0.0, 0.0],
        vectors: [glam::Vec3::X; 4],
        actors: [Some(ray), None, None, None],
    });

    let mut death_scream_count = 0usize;
    let mut death_pop_count = 0usize;
    let mut dark_lum: Option<usize> = None;
    let mut dark_lum_despawned = false;

    // Run 8 seconds (480 ticks): death finishes in ~0.85s, Black Lum hovers 5s then flies past camera & despawns
    for t in 0..480 {
        world.sync_camera(cam_pos, vb_pos - cam_pos);
        world.step(1.0 / 60.0);
        for cmd in world.take_sound_commands() {
            if let r3_sim::SoundCommand::Play { event_id, actor, .. } = cmd {
                if actor == Some(vb) {
                    if event_id == 0x140026 {
                        death_scream_count += 1;
                    }
                    if event_id == 0xf0014 {
                        death_pop_count += 1;
                    }
                }
            }
        }
        if dark_lum.is_none() {
            dark_lum = world.actors.iter().position(|a| a.active && !a.template && a.name.contains("DarkLum"));
            if let Some(dl) = dark_lum {
                eprintln!("tick {t}: Black Lum spawned at {:?} ({})", world.actors[dl].position(), world.describe(dl));
            }
        } else if let Some(dl) = dark_lum {
            if t % 60 == 0 {
                eprintln!("tick {t}: Black Lum active={} pos={:?} speed={:?} bits={:#x} {}", world.actors[dl].active, world.actors[dl].position(), world.actors[dl].speed, world.actors[dl].custom_bits, world.describe(dl));
            }
            if !world.actors[dl].active && !dark_lum_despawned {
                eprintln!("tick {t}: Black Lum despawned cleanly at {:?}", world.actors[dl].position());
                dark_lum_despawned = true;
            }
        }
    }

    assert!(!world.actors[vb].active, "killed Hoodlum should be inactive");
    assert_eq!(death_scream_count, 1, "death scream 0x140026 must play once, not loop");
    assert_eq!(death_pop_count, 1, "death pop 0xf0014 must play once, not loop");
    assert!(dark_lum.is_some(), "killing Hoodlum should spawn Black Lum");
    assert!(dark_lum_despawned, "Black Lum should fly off-screen and despawn after hovering");
}

#[test]
fn wood_10_powerup_suit_swap_and_globox_smooth_idle() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.find("Rayman").unwrap();
    let gb = world.find("BEN_Globox").unwrap();
    let rouade = world.find("BEN_pw_rouade").unwrap();

    for _ in 0..340 {
        world.step(1.0 / 60.0);
    }

    // 1. Globox's idle animation advances continuously past frame 25 without
    // non-Force `ChangeActionSmooth` restarting it to frame 0 every ~1 second.
    let mut gb_max_frame = 0.0f32;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        gb_max_frame = gb_max_frame.max(world.actors[gb].frame);
    }
    assert!(gb_max_frame > 25.0, "Globox idle animation should advance past frame 25 without restarting early, max was {gb_max_frame}");

    // 2. Walking into an unlocked `YAM_mPowerz` (green Vortex can) wakes it up
    // (clearing `NOT_ON_SCREEN` even with bit 13 set) and transforms Rayman
    // into his green Vortex suit (`raybody_tornado.tga`, `ray_haircoptertornado.tga`)
    // with gear swap `(51, 36)`.
    world.actors[rouade].custom_bits &= !0x1a000;
    world.actors[rouade].spo_flags &= !3;
    let pwr_pos = world.actors[rouade].position();
    world.actors[ray].set_position(pwr_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    let body_mat = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Fix, 0x546a4);
    let hair_mat = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Fix, 0x88400);
    assert_eq!(world.material_skins.get(&body_mat).copied(), Some(3), "Rayman body skin should switch to Vortex (3)");
    assert_eq!(world.material_skins.get(&hair_mat).copied(), Some(4), "Rayman hair skin should switch to Vortex (4)");
    assert!(world.actors[ray].object_swaps.contains(&(51, 36)), "Rayman should equip Vortex gear swap (51, 36)");
}

#[test]
fn wood_10_plum_carry_and_platform_riding() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.find("Rayman").unwrap();
    let plum = world
        .actors
        .iter()
        .position(|a| a.model.as_deref() == Some("NIK_mPlum") && a.active)
        .expect("wood_10 should have an active NIK_mPlum");

    for _ in 0..340 {
        world.step(1.0 / 60.0);
    }

    // Standing on a platform plum (`platform_type = 1`) supports Rayman,
    // sets `actor.father = Some(plum)`, and carries Rayman as the plum moves.
    // Disable the hanging plum's script so it remains a grounded platform for this check.
    world.actors[plum].mind = None;
    world.actors[plum].platform_type = 1;
    let plum_pos = world.actors[plum].position();
    let (p_center, p_r) = world.actors[plum]
        .body
        .as_ref()
        .and_then(|b| b.spheres.first())
        .map(|s| (world.actors[plum].transform.transform_point3(s.centre * world.actors[plum].scale), s.radius * world.actors[plum].scale.max_element()))
        .unwrap_or((plum_pos + glam::Vec3::Z * 0.75, 0.85));
    let top_z = p_center.z + p_r;
    world.actors[ray].set_position(glam::Vec3::new(p_center.x, p_center.y, top_z + 0.08));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].speed = glam::Vec3::new(0.0, 0.0, -1.0);
    world.step(1.0 / 60.0);
    assert_eq!(
        world.actors[ray].father,
        Some(plum),
        "Rayman standing on platform plum should become its Hier son (ray_pos={:?}, ray_speed={:?}, on_ground={}, plum_pos={:?}, p_center={:?}, p_r={p_r}, top_z={top_z}, ray_state={:?})",
        world.actors[ray].position(),
        world.actors[ray].speed,
        world.actors[ray].motion.on_ground,
        world.actors[plum].position(),
        p_center,
        world.actors[ray].state,
    );
    assert!(world.actors[ray].motion.on_ground, "Rayman should be grounded on top of platform plum");
    assert!((world.actors[ray].position().z - top_z).abs() < 0.05, "Rayman should rest on plum top cap");
}

#[test]
fn intro_17_cutscenes_parse_and_play_to_completion() {
    let Some(dir) = data() else { return };
    let lvl17 = Level::load(&dir, "intro_17").unwrap();
    let cines = r3_data::level::cine::Cinematics::read(&lvl17).unwrap();
    assert_eq!(cines.entries.len(), 6, "intro_17 should parse all 6 in-engine cutscenes");

    let ai17 = Arc::new(Ai::read(&lvl17).unwrap());
    let chars17 = Characters::read(&lvl17).unwrap();
    let mut world = World::new(&lvl17, ai17, &chars17);
    let ray = world.find("Rayman").unwrap();
    let murf = world.find("NIK_m_MurfyIntro17_I1").unwrap();
    let cag = world.find("NIN_m_CagouCine_Intro17_I1").unwrap();

    for _ in 0..560 {
        world.step(1.0 / 60.0);
    }
    // Move Rayman to the cave entrance trigger (`graph lvl:0x1c5eb8`)
    world.actors[ray].set_position(glam::Vec3::new(315.48, -322.13, -62.81));
    world.actors[ray].prev_transform = world.actors[ray].transform;

    let mut started = false;
    let mut finished = false;
    let mut murf_animated = false;
    let mut cag_animated = false;
    for _ in 0..1000 {
        world.step(1.0 / 60.0);
        if world.cine.is_playing("cine_intro17_01") {
            started = true;
            if world.actors[murf].cine_anim.is_some() {
                murf_animated = true;
            }
            if world.actors[cag].cine_anim.is_some() {
                cag_animated = true;
            }
        } else if started {
            finished = true;
            break;
        }
    }
    assert!(started, "cine_intro17_01 must start when Rayman enters the cave trigger");
    assert!(murf_animated && cag_animated, "both Murfy and Hoodlum tracks must animate during cine_intro17_01");
    assert!(finished, "cine_intro17_01 must finish cleanly after its 241 frames");
    assert!(world.actors[murf].cine_anim.is_none(), "cine_anim override must clear after cutscene completes");
}

#[test]
fn wood_10_cutscene_head_alignment_and_strafe_gated_enemy_lock_on() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);

    let ray = world.find("Rayman").unwrap();
    let gb = world.find("BEN_Globox").unwrap();
    let dc = world.find("BEN_Gen_deathcheck_Recoba").unwrap();
    let vb = world.find("BEN_Vanbuyten").unwrap();

    // 1. Opening cutscene: BEN_Gen_deathcheck_Recoba resolves its DSG PersoArray
    // entries (BEN_Owen, Recoba) instead of falsely triggering on tick 1, and
    // BEN_Globox runs and jumps cleanly down the hill instead of jumping in place.
    let gb_start = world.actors[gb].position();
    for _ in 0..320 {
        world.step(1.0 / 60.0);
    }
    let gb_end = world.actors[gb].position();
    assert_eq!(world.actors[dc].custom_bits & (1u64 << 32), 0, "BEN_Gen_deathcheck_Recoba must not trigger while enemies are alive");
    assert!(world.awake(gb), "BEN_Globox must stay awake after opening cutscene");
    assert!(gb_end.distance(gb_start) > 15.0, "BEN_Globox should run and jump down the hill (start={gb_start:?}, end={gb_end:?})");
    assert!(gb_end.z < gb_start.z - 5.0, "BEN_Globox should descend to the lower clearing (end.z={})", gb_end.z);

    // 2. Rayman's head (channel 0xc) stays aligned with his body across all 4 facings.
    for dir_v in [glam::Vec3::X, -glam::Vec3::X, glam::Vec3::Y, -glam::Vec3::Y] {
        world.actors[ray].face(dir_v);
        for _ in 0..10 {
            world.step(1.0 / 60.0);
        }
        let body_fwd = world.actors[ray].sighting();
        let head_m = world.channel_transform(ray, 0xc).expect("head channel");
        let head_fwd = -head_m.y_axis.truncate().normalize();
        assert!(body_fwd.dot(head_fwd) > 0.85, "head twisted sideways for dir {dir_v:?}: body={body_fwd:?}, head={head_fwd:?}");
    }

    // 3. Channel overrides clear each tick so hands (0xa/0xb) never drift away.
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        for ch in [0xa_i16, 0xb_i16] {
            if let Some(m) = world.channel_transform(ray, ch) {
                let d = m.w_axis.truncate().distance(world.actors[ray].position());
                assert!(d < 3.0, "hand channel {ch:#x} drifted {d:.2}m away from Rayman");
            }
        }
    }

    // 4. Lock-on reticle is gated to active strafe mode and targets enemies in front.
    let vb_pos = world.actors[vb].position();
    let approach = vb_pos + glam::Vec3::new(-8.0, 0.0, 0.0);
    let to_vb = (vb_pos - approach).normalize();
    world.actors[ray].set_position(approach);
    world.actors[ray].face(to_vb);
    world.input.keys.clear();
    for _ in 0..30 {
        world.sync_camera(approach - to_vb * 5.0 + glam::Vec3::Z * 2.0, to_vb);
        world.step(1.0 / 60.0);
    }
    let reticles_no_strafe = world.effects.particles.iter().filter(|p| matches!(p.kind, 10005 | 10033)).count();
    assert!(world.lock_target_position().is_none(), "must not lock on without strafe");
    assert_eq!(reticles_no_strafe, 0, "must not show lock-on reticle without strafe");

    let strafe_key = world.controls.key_for("Key_Strafe").expect("Key_Strafe binding");
    world.input.keys.insert(strafe_key);
    for _ in 0..30 {
        world.sync_camera(approach - to_vb * 5.0 + glam::Vec3::Z * 2.0, to_vb);
        world.step(1.0 / 60.0);
    }
    let locked_actor = world.actors[ray]
        .mind
        .as_ref()
        .and_then(|m| m.vars.get(147))
        .and_then(|v| v.ptr())
        .and_then(|p| world.actor_of(p));
    let reticles_strafe = world.effects.particles.iter().filter(|p| matches!(p.kind, 10005 | 10033)).count();
    assert_eq!(locked_actor, Some(vb), "holding strafe facing BEN_Vanbuyten should lock onto BEN_Vanbuyten");
    assert!(reticles_strafe > 0, "active lock-on should emit reticle particles");
}

#[test]
fn intro_15_cutscene_camera_audio_hud_and_gameplay_transition() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "intro_15").expect("load intro_15");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman actor");
    let ray_cine = world.find("NIN_m_RayCine_Intro15_I2").expect("Ray_Cine actor");

    let mut voices = 0usize;
    let mut sfx = 0usize;
    let mut cam_shots: Vec<glam::Vec3> = Vec::new();
    let mut max_bar_scale = 0.0f32;
    let mut saw_texts = false;
    let mut saw_sprites = false;
    let mut cam_aimed_at_subject = false;
    let mut exited_at: Option<usize> = None;

    for tick in 0..4600 {
        world.step(1.0 / 60.0);
        for cmd in world.take_sound_commands() {
            if let r3_sim::SoundCommand::Play { category, .. } = cmd {
                match category {
                    r3_sim::SoundCategory::Voice => voices += 1,
                    r3_sim::SoundCategory::Sound => sfx += 1,
                    _ => {}
                }
            }
        }
        let hud = world.hud_snapshot();
        if let Some(combo) = hud.cine_combo_hud {
            max_bar_scale = max_bar_scale.max(combo.scale);
        }
        if !hud.texts.is_empty() {
            saw_texts = true;
        }
        if !hud.sprites.is_empty() {
            saw_sprites = true;
        }
        if tick == 40 {
            if let Some((pos, target, _)) = world.camera_view() {
                let fwd = (target - pos).normalize_or_zero();
                let subject = world
                    .channel_transform(ray_cine, 0)
                    .map(|m| m.w_axis.truncate())
                    .unwrap_or_else(|| world.actors[ray_cine].position());
                let to_subject = (subject - pos).normalize_or_zero();
                cam_aimed_at_subject = fwd.dot(to_subject) > 0.5;
            }
        }
        if tick % 30 == 0 {
            if let Some((p, _, _)) = world.camera_view() {
                if cam_shots.last().is_none_or(|prev| prev.distance(p) > 0.5) {
                    cam_shots.push(p);
                }
            }
        }
        if tick > 100 && !world.cinemascope && !world.is_camera_scripted() && world.actors[ray].visible() {
            exited_at = Some(tick);
            break;
        }
    }

    // Let Murfy's immediate post-cutscene tutorial prompt (`NIN_m_MurfyIntro15.rule[5]`)
    // display its `LaunchAGO(125)` card and `JffTxt_Affiche` text.
    for _ in 0..240 {
        world.step(1.0 / 60.0);
        let hud = world.hud_snapshot();
        if !hud.texts.is_empty() {
            saw_texts = true;
        }
        if !hud.sprites.is_empty() {
            saw_sprites = true;
        }
    }

    assert!(cam_aimed_at_subject, "intro_15 cutscene camera must face Ray_Cine (not 180 degrees away)");

    assert!(voices >= 15, "intro_15 opening cutscene should trigger voice lines (got {voices})");
    assert!(sfx > 0, "intro_15 opening cutscene should trigger SFX (got {sfx})");
    assert!(
        cam_shots.len() >= 8,
        "intro_15 cutscene camera should move across shots (got {} distinct positions)",
        cam_shots.len()
    );
    assert!(
        max_bar_scale >= 35.0,
        "Murfy's combo-meter tutorial HUD should appear and zoom in (max scale {max_bar_scale:.1})"
    );
    assert!(
        world.actors[ray].hidden_channels.contains(&0x6f),
        "Rayman's hands (channel 0x6f = 111) must stay hidden after intro_15 opening cutscene until Globox returns them"
    );
    assert!(saw_texts && saw_sprites, "intro_15 should display JffTxt and LaunchAGO(125) HUD panels");
    let exit_tick = exited_at.expect("intro_15 should exit cutscene cleanly into gameplay");
    assert!(exit_tick < 4500, "intro_15 exited unexpectedly late at tick {exit_tick}");
    assert!(world.actors[ray].visible(), "Rayman must be visible after cutscene");

    // Verify player movement works right after transitioning out of the cutscene.
    let start_pos = world.actors[ray].position();
    world.input.stick = [0.0, 1.0];
    for _ in 0..45 {
        world.step(1.0 / 60.0);
    }
    let moved = world.actors[ray].position().distance(start_pos);
    assert!(moved > 1.0, "Rayman should respond to stick movement after cutscene (moved {moved:.2}u)");
}

#[test]
fn swamp_60_cutscene_camera_and_no_origin_teleport() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "swamp_60").expect("load swamp_60");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman actor");

    let mut voices = 0usize;
    let mut sfx = 0usize;
    let mut cam_shots: Vec<glam::Vec3> = Vec::new();
    let mut min_origin_dist = f32::MAX;
    let mut exited_at: Option<usize> = None;

    for tick in 0..2200 {
        world.step(1.0 / 60.0);
        for cmd in world.take_sound_commands() {
            if let r3_sim::SoundCommand::Play { category, .. } = cmd {
                match category {
                    r3_sim::SoundCategory::Voice => voices += 1,
                    r3_sim::SoundCategory::Sound => sfx += 1,
                    _ => {}
                }
            }
        }
        min_origin_dist = min_origin_dist.min(world.actors[ray].position().length());
        if tick % 30 == 0 {
            if let Some((p, _, _)) = world.camera_view() {
                if cam_shots.last().is_none_or(|prev| prev.distance(p) > 0.5) {
                    cam_shots.push(p);
                }
            }
        }
        if tick > 100 && !world.cinemascope && !world.is_camera_scripted() && world.actors[ray].visible() {
            exited_at = Some(tick);
            break;
        }
    }

    assert!(voices >= 3, "swamp_60 opening cutscene should trigger Begoniax/Rayman voices (got {voices})");
    assert!(sfx > 0, "swamp_60 opening cutscene should trigger SFX (got {sfx})");
    assert!(
        cam_shots.len() >= 8,
        "swamp_60 cutscene camera should move across shots (got {} distinct positions)",
        cam_shots.len()
    );
    assert!(
        min_origin_dist > 100.0,
        "swamp_60 cutscene must not teleport Rayman to origin [0,0,0] (min dist {min_origin_dist:.1})"
    );
    assert!(exited_at.is_some(), "swamp_60 should exit cutscene cleanly into gameplay");
    assert!(world.actors[ray].visible(), "Rayman must be visible after swamp_60 cutscene");

    // Verify Rayman exits OUTSIDE the lavatory door (`node 192` is at x ≈ -428.4),
    // not trapped inside the lavatory behind the closed door, and is controllable.
    let start_pos = world.actors[ray].position();
    assert!(
        start_pos.x > -427.0,
        "Rayman must exit outside the lavatory door (x > -427.0), got {start_pos:.2?}"
    );
    world.input.stick = [0.0, 1.0];
    for _ in 0..45 {
        world.step(1.0 / 60.0);
    }
    let moved = world.actors[ray].position().distance(start_pos);
    assert!(moved > 1.0, "Rayman should respond to stick movement after swamp_60 cutscene (moved {moved:.2}u)");
}

#[test]
fn intro_17_piggy_bank_holes_open_at_start_and_close_when_broken() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "intro_17").expect("load intro_17");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);

    // Step past `LevelIntro_17.RULE[0]`'s `TIME_FrozenWait(1)` so the loop
    // hiding all 5 pairs of hole covers (`SuperObjectArray_1` & `_2`) completes.
    for _ in 0..10 {
        world.step(1.0 / 60.0);
    }

    let wid = world.find("World").expect("World actor");
    let hole_spos: Vec<usize> = {
        let m = world.actors[wid].mind.as_ref().unwrap();
        [1usize, 2]
            .into_iter()
            .flat_map(|vi| match &m.vars[vi] {
                r3_sim::Value::Array(items) => items.iter().filter_map(|v| v.ptr()).collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .map(|p| world.spos.iter().position(|s| s.at == p).expect("hole SPO tracked"))
            .collect()
    };
    assert_eq!(hole_spos.len(), 10, "intro_17 should have 5×2 hole cover SPOs");
    for &idx in &hole_spos {
        assert!(!world.spos[idx].visible(), "hole cover SPO[{idx}] must start hidden (hole open)");
    }

    // Wait for `intro_17`'s opening cutscene to finish so `YAM_mRay_Cine` is no
    // longer teleporting Rayman back to the cutscene origin.
    let ray = world.main_actor.expect("Rayman actor");
    for _ in 0..1800 {
        world.step(1.0 / 60.0);
        if !world.cinemascope && !world.is_camera_scripted() && world.actors[ray].visible() {
            break;
        }
    }

    // Walk Rayman past the piggy-bank room entry waypoint (`lvl:0x1d8c08`) so
    // `LevelIntro_17` transitions from RULE[1] -> RULE[2], then move beside
    // `OLP_Tirelire1` and break it via collider hit (type 0, force > 5).
    let entry_wp = r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x1d8c08);
    if let Some(wp) = world.waypoints.get(&entry_wp) {
        let p = wp.position;
        world.actors[ray].set_position(p);
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.actors[ray].speed = glam::Vec3::ZERO;
    }
    for _ in 0..24 {
        world.step(1.0 / 60.0);
    }
    let pig1 = world.find("OLP_Tirelire1").expect("OLP_Tirelire1");
    let pig_pos = world.actors[pig1].position();
    world.actors[ray].set_position(pig_pos + glam::Vec3::new(0.0, -2.0, 0.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].speed = glam::Vec3::ZERO;
    // Deliver a fist hit exactly as `YAM_Poing` does: wake target (`NO_AI` = 0)
    // and attach a damage collider (`type = 0`, `real[1] > 5`).
    world.actors[pig1].custom_bits &= !(1u64 << 16);
    world.actors[pig1].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 250,
        kind: 0,
        reals: [32.0, 255.0, 0.0, 0.0],
        vectors: [glam::Vec3::ZERO; 4],
        actors: [Some(ray), None, None, None],
    });
    for _ in 0..40 {
        world.step(1.0 / 60.0);
    }
    assert!(
        world.actors[pig1].custom_bits & (1u64 << 32) != 0,
        "hitting OLP_Tirelire1 should set custom bit 33 (active={} bits={:#x} too_far={} dist={:.1} rule={:?} collider={:?} ray_pos={:.1?} pig_pos={:.1?})",
        world.actors[pig1].active,
        world.actors[pig1].custom_bits,
        world.actors[pig1].too_far,
        world.actors[pig1].position().distance(world.actors[ray].position()),
        world.actors[pig1].mind.as_ref().and_then(|m| m.rule),
        world.actors[pig1].collider,
        world.actors[ray].position(),
        world.actors[pig1].position(),
    );
    assert!(
        world.spos[hole_spos[0]].visible() && world.spos[hole_spos[5]].visible(),
        "breaking OLP_Tirelire1 must close hole 0 (SPOs {} and {} visible)",
        hole_spos[0],
        hole_spos[5],
    );
    assert!(!world.spos[hole_spos[1]].visible(), "unbroken piggy bank hole 1 must remain open");
}

#[test]
fn rayman_bored_idle_plays_once_and_returns_to_standing_in_wood_10_and_intro_15() {
    let Some(dir) = data() else { return };

    // wood_10: Rayman triggers bored idle `state159` after ~20s, plays it once,
    // and returns cleanly to `state0` (instead of looping `state159` forever).
    let lvl = Level::load(&dir, "wood_10").expect("load wood_10");
    let chars = Characters::read(&lvl).expect("read characters");
    let ai = std::sync::Arc::new(Ai::read(&lvl).expect("read ai"));
    let mut world = World::new(&lvl, ai, &chars);
    let ray = world.main_actor.expect("Rayman actor");
    let rc = chars.characters.iter().find(|c| c.node == world.actors[ray].node).expect("Rayman char");

    let mut entered_159 = false;
    let mut returned_to_0 = false;
    for _ in 0..2400 {
        world.step(1.0 / 60.0);
        let idx = world.actors[ray].state.and_then(|p| rc.states.get(&p)).map(|s| s.index);
        if idx == Some(159) {
            entered_159 = true;
        } else if entered_159 && idx == Some(0) {
            returned_to_0 = true;
            break;
        }
    }
    assert!(entered_159, "Rayman should trigger bored idle state159 in wood_10");
    assert!(returned_to_0, "Rayman must return from bored idle state159 to standing state0 instead of looping");

    // intro_15: after the opening cutscene, Rayman triggers his multi-part
    // bored idle (`197 -> 199 -> 196 -> 201 -> 200 -> 198`) and returns to `state0`,
    // while keeping his hands hidden (channel `0x6f` = 111) until Globox is freed.
    let lvl15 = Level::load(&dir, "intro_15").expect("load intro_15");
    let ch15 = Characters::read(&lvl15).expect("read characters");
    let ai15 = std::sync::Arc::new(Ai::read(&lvl15).expect("read ai"));
    let mut w15 = World::new(&lvl15, ai15, &ch15);
    let r15 = w15.main_actor.expect("Rayman actor");
    let rc15 = ch15.characters.iter().find(|c| c.node == w15.actors[r15].node).expect("Rayman char");

    let mut saw_197 = false;
    let mut saw_198 = false;
    let mut returned_15 = false;
    for _ in 0..7200 {
        w15.step(1.0 / 60.0);
        let idx = w15.actors[r15].state.and_then(|p| rc15.states.get(&p)).map(|s| s.index);
        if idx == Some(197) {
            saw_197 = true;
        } else if saw_197 && idx == Some(198) {
            saw_198 = true;
        } else if saw_198 && idx == Some(0) {
            returned_15 = true;
            break;
        }
    }
    assert!(saw_197 && saw_198, "Rayman should play the full bored idle chain including final state198 in intro_15");
    assert!(returned_15, "Rayman must return from state198 to standing state0 in intro_15");
    assert!(
        w15.actors[r15].hidden_channels.contains(&0x6f),
        "Rayman's hands (channel 0x6f) must remain hidden in intro_15 before freeing Globox"
    );
}

#[test]
fn swamp_60_begoniax_boss_fight() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "swamp_60").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &chars);

    let ray = world.find("Rayman").unwrap();
    let bego = world.find("SET_mBego_I2").unwrap();
    let cam_mgr = world.find("SET_mCamManagerSw60_I1").unwrap();

    // First-person look key exists in fix.lvl controls.
    assert!(world.controls.key_for("Key_Camera_Look").is_some(), "Key_Camera_Look must resolve in controls");

    // Finish opening lavatory cutscene.
    for t in 0..1800 {
        world.step(1.0 / 60.0);
        if t > 100 && !world.cinemascope && !world.is_camera_scripted() && world.actors[ray].visible() {
            break;
        }
    }

    // Enter Bégoniax's hut to trigger CineIntro_Swamp60 and run until it finishes
    // (syncing the orbit camera behind Rayman just as the viewer does during walk-up).
    world.actors[ray].set_position(glam::Vec3::new(-0.2, -38.0, 0.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.sync_camera(glam::Vec3::new(-0.2, -45.0, 3.5), glam::Vec3::Y);
    let mut saw_intro_cine = false;
    for _ in 0..320 {
        world.step(1.0 / 60.0);
        if world.cine.active_names().iter().any(|n| n.eq_ignore_ascii_case("CineIntro_Swamp60")) {
            saw_intro_cine = true;
        }
    }
    assert!(saw_intro_cine, "entering Bégoniax's hut should start CineIntro_Swamp60");
    assert!(world.cine.active_names().is_empty(), "CineIntro_Swamp60 should finish within 320 ticks");
    // Bégoniax must land on the arena floor via end_channel=5 (NOT floating at pelvis height z=1.98).
    let bego_z = world.actors[bego].position().z;
    assert!(bego_z.abs() < 0.5, "Bégoniax should stand on the arena floor after intro cine, got z={bego_z:.2}");

    // Stand on the arena ring facing the cauldron, jump and punch over the solid
    // iron rim through the 0x0018 (WALL | PASS_PROJECTILE) upper cauldron barrier.
    world.actors[bego].set_position(glam::Vec3::new(-0.5, 6.2, 4.43));
    world.actors[bego].prev_transform = world.actors[bego].transform;
    world.actors[ray].set_position(glam::Vec3::new(-0.5, -8.5, 0.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.input.world_stick = glam::Vec3::Y;
    for _ in 0..10 {
        world.step(1.0 / 60.0);
    }
    world.input.world_stick = glam::Vec3::ZERO;

    let shoot_key = world.controls.key_for("Key_Tirer").unwrap();
    let jump_key = world.controls.key_for("Key_Sauter").unwrap();
    world.input.keys.insert(jump_key);
    for t in 0..18 {
        if t == 12 {
            world.input.keys.remove(&jump_key);
        }
        if t == 11 {
            world.input.keys.insert(shoot_key);
        }
        if t == 14 {
            world.input.keys.remove(&shoot_key);
        }
        world.step(1.0 / 60.0);
    }
    let mut potion_max_y = f32::NEG_INFINITY;
    let mut potion_spawned = false;
    for _ in 0..90 {
        world.step(1.0 / 60.0);
        for a in &world.actors {
            if a.active && !a.template && a.model.as_deref() == Some("SET_mPotion") {
                potion_spawned = true;
                potion_max_y = potion_max_y.max(a.position().y);
            }
        }
    }
    assert!(potion_spawned, "jumping and punching cauldron must pass 0x0018 barrier and spawn ALW_mPotion_I5");
    assert!(potion_max_y > 8.0, "cauldron potion should spill out the far side of the cauldron, max_y={potion_max_y:.2}");

    // Holding Right relative to the scripted cauldron camera must smoothly orbit
    // the player AND SET_mCamManagerSw60 in a circle around the cauldron.
    world.actors[ray].set_position(glam::Vec3::new(-0.5, -10.5, 0.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    let cauldron = glam::Vec2::new(-0.48, 0.78);
    let start_ang = (world.actors[ray].position().truncate() - cauldron).y.atan2((world.actors[ray].position().truncate() - cauldron).x);
    let mut cam_entered_orbit = false;
    for _ in 0..120 {
        let cam_yaw = world
            .camera_view()
            .and_then(|(p, tgt, _)| {
                let f = (tgt - p).truncate();
                (f.length_squared() > 1e-4).then(|| f.y.atan2(f.x))
            })
            .unwrap_or(std::f32::consts::FRAC_PI_2);
        let right = glam::Vec3::new(cam_yaw.sin(), -cam_yaw.cos(), 0.0);
        world.input.stick = [1.0, 0.0];
        world.input.world_stick = right;
        world.step(1.0 / 60.0);
        if world.describe(cam_mgr).contains("rule[3]") {
            cam_entered_orbit = true;
            assert!(world.is_camera_scripted(), "Bégoniax bossfight must use the game's scripted camera");
            assert!(!world.is_cutscene_skippable(), "Bégoniax bossfight must not show cutscene skip prompt");
        }
    }
    let end_rel = world.actors[ray].position().truncate() - cauldron;
    let end_ang = end_rel.y.atan2(end_rel.x);
    let swept = (end_ang - start_ang).rem_euclid(std::f32::consts::TAU).to_degrees();
    assert!(cam_entered_orbit, "SET_mCamManagerSw60 must enter orbiting rule[3] when player runs sideways");
    assert!(swept > 60.0 && swept < 180.0, "holding Right should sweep cleanly around the cauldron, swept={swept:.1} deg");
    assert!((end_rel.length() - 11.2).abs() < 2.0, "player should stay on the arena ring while orbiting, r={:.1}", end_rel.length());

    // Defeating Bégoniax on the arena ring must trigger her fleeing sequence
    // (rule[7] -> rule[8]), wake the exit gate (`SET_NIK_mSpoLift_I1`), and
    // activate `SET_GenCamera_Exit0` via `ODA_Director`'s self-ZDD check.
    let exit_cam = world.find("SET_GenCamera_Exit0").expect("SET_GenCamera_Exit0");
    let gate_spo_idx = world
        .spos
        .iter()
        .position(|s| s.at.offset == 0x2220d0)
        .expect("arena exit gate SPO");
    let gate_z0 = world.spos[gate_spo_idx].world.w_axis.z;
    world.input.stick = [0.0, 0.0];
    world.input.world_stick = glam::Vec3::ZERO;
    world.actors[bego].set_position(glam::Vec3::new(-0.48, 10.28, 0.0));
    world.actors[bego].prev_transform = world.actors[bego].transform;
    world.actors[bego].hit_points = 1;
    // Deliver a fatal fist punch collider (`kind = 0`, `reals[1] = 10.0` damage) to Bégoniax.
    world.actors[bego].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 10,
        kind: 0,
        reals: [0.0, 10.0, 0.0, 0.0],
        vectors: [glam::Vec3::ZERO; 4],
        actors: [Some(ray), None, None, None],
    });
    let bego_before = world.describe(bego);
    let mut saw_exit_cutaway = false;
    let mut bego_fled = false;
    for _ in 0..420 {
        world.step(1.0 / 60.0);
        if world.actors[exit_cam].custom_bits & (1u64 << 32) != 0 && world.is_camera_scripted() {
            saw_exit_cutaway = true;
        }
        if world.describe(bego).contains("rule[8]") || !world.actors[bego].active {
            bego_fled = true;
        }
    }
    assert!(bego_fled, "defeating Bégoniax must transition her into fleeing rule[8] (before={bego_before}, after={}, hp={})", world.describe(bego), world.actors[bego].hit_points);
    assert!(saw_exit_cutaway, "SET_GenCamera_Exit0 cutaway must trigger when Bégoniax flees");
    let gate_z1 = world.spos[gate_spo_idx].world.w_axis.z;
    assert!(gate_z1 > gate_z0 + 1.0, "arena exit gate SPO must rise after defeating Bégoniax (z0={gate_z0:.2}, z1={gate_z1:.2})");

    // Walking into the mirror-room trigger (`JEJ_YAM_detectRay_Cine`'s ZDD box) must launch `CineFin_Swamp60`.
    let cine_trigger = world.find("JEJ_YAM_detectRay_Cine").expect("JEJ_YAM_detectRay_Cine");
    let launcher = world.find("SET_BasicCineLauncher_CineFin").expect("SET_BasicCineLauncher_CineFin");
    let box_center_local = world.actors[cine_trigger]
        .zones
        .as_ref()
        .and_then(|z| z.set.zones[0].first())
        .and_then(|s| s.first())
        .map(|s| s.centre())
        .unwrap_or(glam::Vec3::ZERO);
    let trig_pos = world.actors[cine_trigger].render_transform().transform_point3(box_center_local);
    world.actors[ray].set_position(trig_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    let mut saw_cine_fin = false;
    for _ in 0..60 {
        world.step(1.0 / 60.0);
        if world.cine.is_playing("CineFin_Swamp60") {
            saw_cine_fin = true;
            break;
        }
    }
    assert!(
        saw_cine_fin,
        "entering JEJ_YAM_detectRay_Cine must launch CineFin_Swamp60 (trig={} cb={:#x} detects={} zones={:?}, launcher={} active={} text0={:?}, active_cines={:?})",
        world.describe(cine_trigger),
        world.actors[cine_trigger].custom_bits,
        world.detects(cine_trigger, Some(0), ray),
        world.actors[cine_trigger].zones.as_ref().map(|z| (&z.set.zones[0], &z.on[0], z.forced[0])),
        world.describe(launcher),
        world.actors[launcher].active,
        world.actors[launcher].mind.as_ref().and_then(|m| m.vars.first()),
        world.cine.active_names(),
    );
}

#[test]
fn snipe_00_shock_rocket_minigame_starts_and_steers_with_mouse() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "snipe_00").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);

    // Let Levelsnipe_00 initialize and spawn the Shock Rocket (`ALW_Poing_I2`).
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }

    // Press Jump twice (`pad_buttons(14)` = `EngineMenu_Enter` + `Key_Sauter`):
    // 1st press opens the minigame instructions screen, 2nd press starts gameplay.
    let jump_key = world.controls.key_for("Key_Sauter").expect("Key_Sauter");
    let shoot_key = world.controls.key_for("Key_Tirer").expect("Key_Tirer");
    for _ in 0..2 {
        world.input.keys.insert(jump_key);
        world.input.pad_buttons.insert(14);
        for _ in 0..4 {
            world.step(1.0 / 60.0);
        }
        world.input.keys.clear();
        world.input.pad_buttons.clear();
        for _ in 0..15 {
            world.step(1.0 / 60.0);
        }
    }

    let rocket = world.shock_rocket_actor().expect("snipe_00 must detect active Shock Rocket without Rayman.Boolean_132");
    assert!(world.is_camera_scripted(), "camera must follow the Shock Rocket in snipe_00");
    assert!(!world.is_cutscene_skippable(), "Shock Rocket minigame must not offer cutscene skip");

    // Mouse aiming in rule[6] must steer the rocket smoothly and persist across sim ticks.
    let before_aim = world.actors[rocket].sighting();
    assert!(world.steer_shock_rocket(80.0, -40.0));
    let after_aim = world.actors[rocket].sighting();
    assert!(before_aim.angle_between(after_aim) > 0.15, "mouse aim must rotate rocket in snipe_00 ({before_aim} -> {after_aim})");
    // Re-center down the tunnel before firing so the rocket doesn't immediately hit the side wall.
    assert!(world.steer_shock_rocket(-80.0, 40.0));
    for _ in 0..5 {
        world.step(1.0 / 60.0);
    }

    // Fire the rocket with Key_Tirer and verify it launches into flight (rule[4]) and steers mid-flight.
    let start_pos = world.actors[rocket].position();
    world.input.keys.insert(shoot_key);
    for _ in 0..3 {
        world.step(1.0 / 60.0);
    }
    world.input.keys.clear();
    for _ in 0..10 {
        world.step(1.0 / 60.0);
    }
    let flying_pos = world.actors[rocket].position();
    assert!(
        flying_pos.distance(start_pos) > 1.0,
        "pressing shoot in snipe_00 must launch the rocket forward ({start_pos} -> {flying_pos}, desc={})",
        world.describe(rocket)
    );
    let before_steer = world.actors[rocket].sighting();
    assert!(world.steer_shock_rocket(-150.0, 50.0), "rocket should still be steerable mid-flight (desc={})", world.describe(rocket));
    let after_steer = world.actors[rocket].sighting();
    assert!(before_steer.angle_between(after_steer) > 0.15, "mouse must steer rocket mid-flight in snipe_00");

    // 1. WIN end condition: flying the rocket toward `BEN_Gen_cible` from 6u in front
    // must hit `BEN_Gen_cible`'s ZDE (setting `ZHT_BonusInterface` win bit 29, NOT lose
    // bit 30!) and after 5s call `PlayerIsDead()` (`reload_requested == true`).
    let target = world.find("BEN_Gen_cible").expect("BEN_Gen_cible");
    let bonus_ui = world.find("NIN_ZHT_BonusInterface_I1").expect("NIN_ZHT_BonusInterface_I1");
    let target_pos = world.actors[target].position();
    let approach_dir = (target_pos - world.actors[rocket].position()).normalize_or(glam::Vec3::Y);
    world.actors[rocket].set_position(target_pos - approach_dir * 6.0);
    world.actors[rocket].prev_transform = world.actors[rocket].transform;
    world.actors[rocket].face(approach_dir);
    let mut saw_win = false;
    let mut saw_lose = false;
    let mut saw_reload = false;
    for _ in 0..420 {
        world.step(1.0 / 60.0);
        if world.actors[bonus_ui].custom_bits & (1u64 << 28) != 0 {
            saw_win = true;
        }
        if world.actors[bonus_ui].custom_bits & (1u64 << 29) != 0 {
            saw_lose = true;
        }
        if world.game_flow.take_reload_requested() {
            saw_reload = true;
            break;
        }
    }
    assert!(
        saw_win && !saw_lose,
        "flying into BEN_Gen_cible must set win bit 29 (saw_win={saw_win}, saw_lose={saw_lose}, bonus={}, world={}, rocket={} at {:?}, target at {:?})",
        world.describe(bonus_ui),
        world.find("World").map(|w| world.describe(w)).unwrap_or_default(),
        world.describe(rocket),
        world.actors[rocket].position(),
        target_pos,
    );
    assert!(
        saw_reload,
        "ZHT_BonusInterface must trigger PlayerIsDead reload 5s after win (bonus={})",
        world.describe(bonus_ui)
    );
}

#[test]
fn moor_19_underwater_swimming_recovers_and_boss_camera_activates() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_19").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &chars);

    let ray = world.find("Rayman").expect("Rayman");
    let celoche = world.find("XAP_Celoche").expect("XAP_Celoche");

    // Step past intro cine until Rayman has playable control (note: `CINE_moor_19_00`
    // is a looping ambient cine without a camera track, so wait on `!is_cutscene_skippable()`).
    for t in 0..1800 {
        world.step(1.0 / 60.0);
        let locked = world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.vars.get(4))
            .is_some_and(|v| v.int() > 0);
        if t > 100 && !world.is_cutscene_skippable() && !world.cinemascope && !locked && !world.describe(ray).contains("rule[71]") {
            break;
        }
    }
    // Drop Rayman onto the water surface at `XAP_GenDetecteRay_Plonge` and set
    // the plunge detector bit 33 so `Levelmoor_19.rule[3]` sets `Rayman.Boolean_36 = 1`
    // and transitions him into deep underwater swimming (`rule[55]` -> `rule[49]`/`rule[54]`).
    let plonge_pos = world
        .find("XAP_GenDetecteRay_Plonge")
        .map(|a| {
            world.actors[a].custom_bits |= 1u64 << 32; // custom bit 33 (1-based)
            world.actors[a].position()
        })
        .unwrap_or(glam::Vec3::new(204.1, -180.0, -12.7));
    world.actors[ray].set_position(plonge_pos + glam::Vec3::new(0.0, 0.0, 0.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for _ in 0..90 {
        world.step(1.0 / 60.0);
    }

    let cam_fight = world.find("SET_ODA_GenCamera_CamFight2").expect("SET_ODA_GenCamera_CamFight2");
    world.actors[cam_fight].custom_bits |= 1u64 << 32; // custom bit 33 (1-based)
    world.actors[celoche].custom_bits |= 1u64 << 32; // XAP_Celoche combat active bit 33 (Perso_4 of CamFight2)
    // Position Rayman inside `SET_ODA_GenCamera_CamFight2`'s ZDD trigger box on the Céloche arena floor (`z = -29.42`).
    let arena_pos = glam::Vec3::new(209.2, 79.3, -28.5);
    world.actors[ray].set_position(arena_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;

    // Let Rayman swim in the Céloche arena and verify `ODA_Director` engages
    // `SET_ODA_GenCamera_CamFight2` as a non-skippable scripted bossfight camera
    // that stays wide and unobstructed (never slammed into Rayman's head by
    // the z = -29.4 one-way ceiling backface) and frames Céloche cleanly.
    let mut saw_boss_cam = false;
    let mut max_cam_dist = 0.0f32;
    let mut best_celoche_dot = -1.0f32;
    for _ in 0..240 {
        world.input.stick = [0.0, 1.0];
        world.input.world_stick = glam::Vec3::new(1.0, 0.0, 0.0);
        world.step(1.0 / 60.0);
        if world.is_camera_scripted() && !world.is_cutscene_skippable() {
            saw_boss_cam = true;
            if let Some((cam_pos, cam_tgt, _)) = world.camera_view() {
                let d = cam_pos.distance(world.actors[ray].position());
                max_cam_dist = max_cam_dist.max(d);
                let look = (cam_tgt - cam_pos).normalize_or_zero();
                let to_cel = (world.actors[celoche].position() - cam_pos).normalize_or_zero();
                best_celoche_dot = best_celoche_dot.max(look.dot(to_cel));
            }
        }
    }
    assert!(world.actors[celoche].active, "XAP_Celoche should be active in moor_19");
    let oda = world.find("ODA_Director").map(|a| world.describe(a)).unwrap_or_default();
    let cam_desc = world.find("StdCamer").map(|a| world.describe(a)).unwrap_or_default();
    assert!(
        saw_boss_cam,
        "moor_19 underwater Céloche arena must use the game's bossfight camera without cutscene skip (oda={oda}, cam={cam_desc}, ray={} at {:?}, scripted={}, boss={}, skippable={}, cine_scope={}, cines={:?}, tgt={:?}, forced=({}, {}, {}))",
        world.describe(ray),
        world.actors[ray].position(),
        world.is_camera_scripted(),
        world.is_boss_camera_active(),
        world.is_cutscene_skippable(),
        world.cinemascope,
        world.cine.active_names(),
        world.camera.layers[1].target_actor.map(|t| world.actors[t].name.as_str()),
        world.camera.forced_position_active,
        world.camera.forced_target_active,
        world.camera.forced_ref_axis_active,
    );
    assert!(
        max_cam_dist > 8.0,
        "moor_19 CamFight2 must not collapse onto Rayman's head against the z=-29.4 ceiling backface (max_cam_dist={max_cam_dist:.2})"
    );
    assert!(
        best_celoche_dot > 0.70,
        "moor_19 CamFight2 must frame Céloche across Rayman instead of turning away (best_celoche_dot={best_celoche_dot:.2})"
    );

    // If `StdCamer` drops to normal follow-cam (`StdCam.rule[2]`, only `forced_ref_axis_active`),
    // `is_boss_camera_active()` must NOT hijack free swimming.
    world.camera.forced_position_active = false;
    world.camera.forced_target_active = false;
    world.camera.forced_ref_axis_active = true;
    assert!(
        !world.is_boss_camera_active(),
        "normal follow-cam ref_axis without forced pos/target must not hijack free swimming in moor_19"
    );

    // Now pitch Rayman steeply nose-down (-80 deg, simulating exiting a
    // loop-the-loop) and verify swimming recovers smoothly back to horizontal
    // rather than staying stuck swimming downwards.
    let pitch = (-80.0_f32).to_radians();
    let sight = glam::Vec3::new(pitch.cos(), 0.0, pitch.sin());
    let y = -sight;
    let bank = glam::Vec3::new(-pitch.sin(), 0.0, pitch.cos());
    let x = y.cross(bank).normalize();
    let p = world.actors[ray].position();
    let mut pitched = glam::Mat4::from_mat3(glam::Mat3::from_cols(x, y, x.cross(y)));
    pitched.w_axis = p.extend(1.0);
    world.actors[ray].transform = pitched;
    world.actors[ray].prev_transform = pitched;

    // Release stick so Rayman enters underwater idle (`rule[54]`) or swims on
    // floor (`rule[49]`) and levels out cleanly.
    world.input.stick = [0.0, 0.0];
    world.input.world_stick = glam::Vec3::ZERO;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let after_bank = world.actors[ray].rotation().z_axis;
    let after_sight = world.actors[ray].sighting();
    assert!(
        after_bank.z > 0.85 && after_sight.z.abs() < 0.45,
        "Rayman must recover from nose-down underwater pitch instead of staying stuck (bank={after_bank}, sight={after_sight}, desc={})",
        world.describe(ray)
    );
}

#[test]
fn moor_00_globox_bubbles_courtyard_enemies_and_powerup_audio() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_00").expect("load moor_00");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");

    // Let the opening intro cutscene finish at spawn so the spawn-sector
    // intro controller clears Rayman's `NO_AI` before we teleport him away.
    for t in 0..900 {
        world.step(1.0 / 60.0);
        if t > 30 && !world.cinemascope && world.cine.active_names().is_empty() && (world.actors[ray].custom_bits & (1u64 << 16)) == 0 {
            break;
        }
    }

    // 1. Props with `perso->dynam == NULL` (`XAP_GlobAccessoire_Alcool`, `Prune`)
    // must NOT fall through the floor under their state's gravity.
    let globox = world.find("Globox").expect("Globox");
    let alcool = world.find("XAP_GlobAccessoire_Alcool").expect("XAP_GlobAccessoire_Alcool");
    let prune = world.find("XAP_GlobAccessoire_Prune").expect("XAP_GlobAccessoire_Prune");
    let barrel = world.find("XAP_Barrel").expect("XAP_Barrel");
    let bulles = world.find("XAP_GlobAccessoire_Bulles").expect("XAP_GlobAccessoire_Bulles");
    assert!(
        world.actors[alcool].position().z > -10.5,
        "XAP_GlobAccessoire_Alcool (dynam=NULL) must stay on ground, got {:?}",
        world.actors[alcool].position()
    );
    assert!(
        world.actors[prune].position().z > -12.0,
        "XAP_GlobAccessoire_Prune (dynam=NULL) must stay on ground, got {:?}",
        world.actors[prune].position()
    );

    // 2. Place Globox on the Graph_0 waypoint beside XAP_GlobAccessoire_Alcool:
    // he must drink & destroy XAP_Barrel, emit rising drunk bubbles (`LaunchAGO(9)`),
    // and spawn his giant bouncy bubble into `XAP_GlobAccessoire_Bulles`'s cheap list.
    let glob_graph_ptr = world.actors[globox].mind.as_ref().and_then(|m| m.vars[0].ptr()).expect("Globox Graph_0");
    let alcool_pos = world.actors[alcool].position();
    let alcool_wp = world
        .graphs
        .get(&glob_graph_ptr)
        .expect("Globox graph")
        .nodes
        .iter()
        .filter_map(|n| n.waypoint)
        .min_by(|a, b| {
            let da = world.waypoints.get(a).map_or(f32::MAX, |w| w.position.distance(alcool_pos));
            let db = world.waypoints.get(b).map_or(f32::MAX, |w| w.position.distance(alcool_pos));
            da.total_cmp(&db)
        })
        .expect("nearest wp to alcool");
    let wp_pos = world.waypoints[&alcool_wp].position;
    world.actors[globox].set_position(wp_pos);
    world.actors[globox].prev_transform = world.actors[globox].transform;
    if let Some(m) = world.actors[globox].mind.as_mut() {
        m.vars[5] = r3_sim::Value::Ptr(Some(alcool_wp));
    }
    world.actors[ray].set_position(wp_pos + glam::Vec3::new(-4.0, 0.0, 0.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;

    let mut saw_bubble_ago9 = 0usize;
    for _ in 0..900 {
        world.step(1.0 / 60.0);
        saw_bubble_ago9 += world
            .effects
            .sprites()
            .iter()
            .filter(|s| s.material.map(|p| p.offset) == Some(0x2e6634))
            .count();
    }
    assert!(!world.actors[barrel].active, "Globox must drink and destroy XAP_Barrel");
    let bulles_items: usize = world
        .cheap_lists
        .iter()
        .filter(|l| l.owner == bulles)
        .map(|l| l.items.iter().filter(|i| i.active).count())
        .sum();
    assert!(bulles_items >= 1, "Globox must spawn bouncy plum-juice bubble(s) into XAP_GlobAccessoire_Bulles");
    assert!(saw_bubble_ago9 > 0, "Drunk Globox must emit rising LaunchAGO(9) bubbles");

    // 3. Once LevelMoor_00 reaches rule[1] and XAP_Barrel is destroyed, all 4
    // courtyard snipers must wake up and become visible.
    let w_id = world.find("World").expect("World");
    let rule1_ptr = {
        let model = world.actors[w_id].mind.as_ref().unwrap().model;
        world.ai().models[&model].rules[1].at
    };
    if let Some(m) = world.actors[w_id].mind.as_mut() {
        m.rule = Some(rule1_ptr);
    }
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    for name in ["PSY_CagouSnipeBase003", "PSY_CagouSnipeBase_02", "PSY_CagouSnipeBase_01", "XAP_CagouSnipeBase_01"] {
        let a = world.find(name).expect(name);
        assert!(world.actors[a].visible(), "{name} must become visible once XAP_Barrel is destroyed");
        assert!(world.actors[a].custom_bits & (1u64 << 16) == 0, "{name} must have NO_AI cleared");
    }

    // 4. Suit powerup expiry must emit the 2s alert (`0x000b0046`), stop alert
    // (`0x000b0047`), and power-down jingle (`0x003b0027`).
    let global = world.find("global").expect("global");
    let now_ms = world.clock.time_ms as i32;
    if let Some(m) = world.actors[global].mind.as_mut() {
        m.vars[0] = r3_sim::Value::Int(2); // LockJaw suit
        m.vars[1] = r3_sim::Value::Int(now_ms);
        m.vars[2] = r3_sim::Value::Int(3500);
    }
    let _ = world.take_sound_commands();
    let mut emitted = Vec::new();
    for _ in 0..300 {
        world.step(1.0 / 60.0);
        for cmd in world.take_sound_commands() {
            if let r3_sim::SoundCommand::Play { event_id, .. } = cmd {
                emitted.push(event_id);
            }
        }
    }
    assert!(emitted.contains(&0x000b_0046), "must emit Play_RSb_TimerOffAlert01 (0x000b0046)");
    assert!(emitted.contains(&0x000b_0047), "must emit Stop_RSb_TimerOffAlert01 (0x000b0047)");
    assert!(emitted.contains(&0x003b_0027), "must emit Play_MJ_Rm_01PowerDown (0x003b0027)");
}

#[test]
fn wood_10_matuvu_first_person_look_targeting_awards_points() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").expect("load wood_10");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");
    let frog = world.find("BEN_cameleon").expect("BEN_cameleon");

    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }

    // Stand 8 units away along the Matuvu's banking normal (unobstructed LOS),
    // enter viewer first-person look mode aimed directly at the Matuvu, and hold
    // aim for > 1.5s.
    let frog_pos = world.actors[frog].position();
    let frog_up = world.actors[frog].rotation().z_axis.normalize_or(glam::Vec3::Z);
    let eye = frog_pos + frog_up * 8.0;
    world.actors[ray].set_position(eye - glam::Vec3::new(0.0, 0.0, 1.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    let forward = (frog_pos - eye).normalize();

    let mut saw_reticle = false;
    let mut saw_points = false;
    let grat = world.find("YAM_GenGratificator_I1");
    for _ in 0..160 {
        world.set_first_person_look(Some((eye, forward, 2.0)));
        world.step(1.0 / 60.0);
        if !world.effects.hud_sprites.is_empty() {
            saw_reticle = true;
        }
        if let Some(g) = grat {
            if world.actors[g]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(16))
                .is_some_and(|v| v.int() >= 250)
            {
                saw_points = true;
            }
        }
    }
    assert!(saw_reticle, "aiming at Matuvu in first-person look mode must display the lock-on reticle");
    assert!(
        saw_points || !world.actors[frog].active,
        "holding first-person aim on BEN_cameleon for 1.5s must award +250 points and trigger Matuvu capture (frog={}, active={})",
        world.describe(frog),
        world.actors[frog].active,
    );
}

#[test]
fn moor_00_red_powerup_progression_shoe_kart_and_plum() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_00").expect("load moor_00");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("read ai"));
    let chars = Characters::read(&level).expect("read characters");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");

    // End the opening intro cutscene so `LevelMoor_00.rule[0]` finishes hiding
    // locked actors and Rayman stays where we place him.
    for t in 0..300 {
        world.step(1.0 / 60.0);
        if t > 30 && !world.cinemascope && world.cine.active_names().is_empty() {
            break;
        }
    }

    // 1. Check XAP_PasDeVis_01 (Vortex mushroom): hitting it with Green Vortex
    // (`global.Int_0 = 0`, `ALW_GenLock_I4` sets `CustomFloat(0) = 2.0`) must
    // screw it down and set bit 33, which makes `LevelMoor_00.rule[4]` wake
    // `XAP_TeensyGhost_02`.
    let pas = world.find("XAP_PasDeVis_01").expect("XAP_PasDeVis_01");
    let ghost2 = world.find("XAP_TeensyGhost_02").expect("XAP_TeensyGhost_02");
    // Stand in `XAP_PasDeVis_01`'s sector so the mushroom is active.
    let pas_pos = world.actors[pas].position();
    world.actors[ray].set_position(pas_pos + glam::Vec3::new(3.0, 0.0, 0.5));
    let w_id = world.find("World").expect("World");
    let rule4_ptr = {
        let model = world.actors[w_id].mind.as_ref().unwrap().model;
        world.ai().models[&model].rules[4].at
    };
    if let Some(m) = world.actors[w_id].mind.as_mut() {
        m.rule = Some(rule4_ptr);
    }
    // Simulate Green Vortex hit waking XAP_PasDeVis_01 with CustomFloat(0) = 2.0
    world.actors[pas].custom_bits &= !(1u64 << 16);
    world.actors[pas].custom.insert((b'f', 0), r3_sim::Value::Float(2.0));
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    assert!(world.actors[pas].custom_bits & (1u64 << 32) != 0, "XAP_PasDeVis_01 must finish screwing and set bit 33");
    assert!(world.actors[ghost2].visible(), "LevelMoor_00.rule[4] must wake XAP_TeensyGhost_02");

    // 2. Check XAP_TeensyGhost_02: hitting it with collider type 0 (Rayman's punch)
    // must make it fly down its graph and wake `XAP_Mic_mRayKart_I1`!
    let kart = world.find("XAP_Mic_mRayKart_I1").expect("XAP_Mic_mRayKart_I1");
    let powerz = world.find("XAP_Powerz_Force").expect("XAP_Powerz_Force");
    assert!(!world.actors[kart].visible(), "XAP_Mic_mRayKart_I1 starts hidden until TeensyGhost_02 wakes it");
    assert!(!world.actors[powerz].visible(), "XAP_Powerz_Force starts hidden until Shoe Kart duel is won");

    // End the opening intro cutscene so `LevelMoor_00.rule[0]` finishes hiding
    // locked actors and Rayman stays where we place him.
    for t in 0..300 {
        world.step(1.0 / 60.0);
        if t > 30 && !world.cinemascope && world.cine.active_names().is_empty() {
            break;
        }
    }

    // Place Rayman right next to XAP_TeensyGhost_02 and deliver a punch collider (`type 0`).
    let g2_pos = world.actors[ghost2].position();
    world.actors[ray].set_position(g2_pos + glam::Vec3::new(0.0, -2.0, 0.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ghost2].custom_bits &= !(1u64 << 16);
    world.actors[ghost2].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 250,
        kind: 0,
        reals: [0.0; 4],
        vectors: [glam::Vec3::ZERO; 4],
        actors: [None; 4],
    });
    for _ in 0..900 {
        // Keep Rayman following nearby so `NO_ANIM_TOO_FAR` doesn't pause the ghost while flying down.
        let gp = world.actors[ghost2].position();
        world.actors[ray].set_position(gp + glam::Vec3::new(0.0, -3.0, 0.0));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.step(1.0 / 60.0);
        if world.actors[kart].visible() {
            break;
        }
    }
    assert!(world.actors[kart].visible(), "Punching XAP_TeensyGhost_02 must wake XAP_Mic_mRayKart_I1 (ghost2={})", world.describe(ghost2));

    // 3. Board XAP_Mic_mRayKart_I1 -> must finish boarding anim (`kart.state5`) and spawn `ALW_BadKart`.
    let kart_pos = world.actors[kart].position();
    world.actors[ray].set_position(kart_pos + glam::Vec3::new(0.5, 0.0, 0.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.actors[kart].mind.as_ref().and_then(|m| m.vars.get(17)).and_then(|v| v.ptr()).is_some() {
            break;
        }
    }
    let bad_ptr = world.actors[kart].mind.as_ref().and_then(|m| m.vars.get(17)).and_then(|v| v.ptr());
    let bad = bad_ptr.and_then(|p| world.actors.iter().position(|a| a.data == p)).expect("kart must spawn ALW_BadKart");

    // 3b. While driving the Shoe Kart (`Mic_mRayKart` applies `ChannelOverride`
    // rotations onto the shoe & Rayman's miniature channels), `apply_channel_overrides`
    // must preserve every channel's animated scale (shoe ~1.0x, miniature Rayman ~0.28x).
    world.input.stick = [1.0, 1.0];
    world.input.world_stick = glam::Vec3::X;
    let mut checked_kart_scale = false;
    let mut saw_miniature_rayman = false;
    let kart_ch = chars.characters.iter().find(|c| c.node == world.actors[kart].node).expect("kart character");
    let kart_bank = &chars.banks[kart_ch.bank];
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        if !world.actors[kart].channel_overrides.is_empty() {
            if let Some(st_ptr) = world.actors[kart].state {
                if let Some(anim) = kart_ch.states.get(&st_ptr).and_then(|s| s.animation) {
                    if let Ok(pose) = kart_bank.pose(anim as usize, world.actors[kart].frame) {
                        let base_worlds = r3_sim::apply_channel_overrides(
                            world.actors[kart].render_transform(),
                            &pose,
                            None,
                        );
                        let worlds = r3_sim::apply_channel_overrides(
                            world.actors[kart].render_transform(),
                            &pose,
                            Some(&world.actors[kart].channel_overrides),
                        );
                        for (ci, ch) in pose.channels.iter().enumerate() {
                            let bs = glam::Vec3::new(
                                base_worlds[ci].x_axis.truncate().length(),
                                base_worlds[ci].y_axis.truncate().length(),
                                base_worlds[ci].z_axis.truncate().length(),
                            );
                            let es = glam::Vec3::new(
                                worlds[ci].x_axis.truncate().length(),
                                worlds[ci].y_axis.truncate().length(),
                                worlds[ci].z_axis.truncate().length(),
                            );
                            assert!(
                                (es - bs).length() < 1e-3,
                                "RayKart channel {} scale drifted under override: base={bs:?} eff={es:?}",
                                ch.id
                            );
                            if bs.x < 0.45 && world.actors[kart].channel_overrides.contains_key(&ch.id) {
                                saw_miniature_rayman = true;
                            }
                            if world.actors[kart].channel_overrides.contains_key(&ch.id) {
                                checked_kart_scale = true;
                            }
                        }
                    }
                }
            }
        }
        if checked_kart_scale && saw_miniature_rayman {
            break;
        }
    }
    assert!(checked_kart_scale, "expected Mic_mRayKart to apply channel_overrides while driving");
    assert!(saw_miniature_rayman, "expected RayKart to preserve miniature ~0.28x scale on overridden Rayman channels");

    // 4. Drive straight into ALW_BadKart with boost active (`Int_11 > 0` for >400ms)
    // and verify `separate_bodies()` does NOT prevent closing < 0.70u, damaging it,
    // and spawning `XAP_Powerz_Force`!
    let mut min_dist = f32::MAX;
    let mut hits = 0;
    let mut prev_hp = world.actors[bad].hit_points;
    for step in 0..780 {
        let kp = world.actors[kart].position();
        let bp = world.actors[bad].position();
        let d = kp.distance(bp);
        min_dist = min_dist.min(d);
        if step % 90 == 0 && world.actors[bad].active {
            let fwd = world.actors[bad].sighting().with_z(0.0).normalize_or(glam::Vec3::X);
            let start = bp - fwd * 1.8;
            world.actors[kart].set_position(start);
            world.actors[kart].prev_transform = world.actors[kart].transform;
            world.actors[kart].face(fwd);
            // Trigger boost with `Int_11` already 500ms elapsed so ramming deals full damage.
            if let Some(m) = world.actors[kart].mind.as_mut() {
                m.vars[11] = r3_sim::Value::Int((world.clock.time_ms as i32).saturating_sub(500).max(1));
            }
        }
        let to_bad = glam::Vec3::new(bp.x - kp.x, bp.y - kp.y, 0.0).normalize_or(glam::Vec3::X);
        world.input.stick = [0.0, 1.0];
        world.input.world_stick = to_bad;
        world.step(1.0 / 60.0);
        if world.actors[bad].hit_points < prev_hp {
            hits += 1;
            prev_hp = world.actors[bad].hit_points;
        }
        if world.actors[powerz].visible() {
            break;
        }
    }
    assert!(min_dist < 0.70, "Shoe Kart must close within 0.70u of ALW_BadKart (min_dist={min_dist:.3})");
    assert!(hits > 0, "Boost-ramming ALW_BadKart must deal damage (bad_hp={})", world.actors[bad].hit_points);
    // Keep stepping after defeat so `Mic_mRayKart.rule[5]` finishes its 2s reveal countdown.
    for _ in 0..180 {
        world.step(1.0 / 60.0);
        if world.actors[powerz].visible() {
            break;
        }
    }
    assert!(
        world.actors[powerz].visible(),
        "Defeating ALW_BadKart must wake and reveal XAP_Powerz_Force (kart={}, bad_hp={}, bad_active={}, powerz={})",
        world.describe(kart),
        world.actors[bad].hit_points,
        world.actors[bad].active,
        world.describe(powerz),
    );
}

#[test]
fn moor_00_and_moor_30_matuvu_targeting_works_through_stdcam_and_cliff_backfaces() {
    let Some(dir) = data() else { return };
    for (lvl_name, frog_name) in [("moor_00", "XAP_Chameleon_01"), ("moor_30", "XAP_NIK_mChameleon_I3")] {
        let level = Level::load(&dir, lvl_name).expect(lvl_name);
        let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
        let chars = Characters::read(&level).expect("chars");
        let mut world = World::new(&level, ai, &chars);
        let ray = world.main_actor.expect("Rayman");
        let frog = world.find(frog_name).expect(frog_name);

        // Let any opening cutscene start and finish so Rayman stays where we place him.
        for t in 0..1800 {
            world.step(1.0 / 60.0);
            if t >= 30 && !world.cinemascope && world.cine.active_names().is_empty() {
                break;
            }
        }
        // Place Rayman 10u in front of the cliff-perched Matuvu and aim in first-person
        // look mode for 2.2s (holding through `StdCam` `Cam_SetCameraModeForEngine(0)` ticks).
        let frog_pos = world.actors[frog].position();
        let bank = world.actors[frog].rotation().z_axis.normalize_or(glam::Vec3::Z);
        let eye = frog_pos + bank * 10.0;
        let fwd = (frog_pos - eye).normalize();
        let grat = world.find("YAM_GenGratificator_I1");
        let mut saw_reticle = false;
        let mut saw_points = false;
        for _ in 0..160 {
            world.actors[ray].set_position(eye - glam::Vec3::new(0.0, 0.0, 1.5));
            world.actors[ray].prev_transform = world.actors[ray].transform;
            world.set_first_person_look(Some((eye, fwd, 2.0)));
            world.step(1.0 / 60.0);
            if world.effects.hud_sprites.iter().any(|s| s.slot == 10 && s.alpha > 0.1) {
                saw_reticle = true;
            }
            if let Some(g) = grat {
                if world.actors[g].mind.as_ref().and_then(|m| m.vars.get(16)).is_some_and(|v| v.int() >= 250) {
                    saw_points = true;
                }
            }
            if !world.actors[frog].active {
                break;
            }
        }
        assert!(
            saw_reticle,
            "{lvl_name} {frog_name} must display Matuvu reticle (slot 10) in first-person look mode (desc={}, cine={}, cines={:?}, ray={:.1}, frog={:.1}, awake={}, too_far={}, bits={:#x}, b7={:?}, v5={:?})",
            world.describe(frog),
            world.cinemascope,
            world.cine.active_names(),
            world.actors[ray].position(),
            world.actors[frog].position(),
            world.awake(frog),
            world.too_far(frog),
            world.actors[frog].custom_bits,
            world.actors[frog].mind.as_ref().and_then(|m| m.vars.get(7)),
            world.actors[frog].mind.as_ref().and_then(|m| m.vars.get(5)),
        );
        assert!(
            saw_points || !world.actors[frog].active,
            "{lvl_name} {frog_name} must award +250 points and capture after 1.5s aim (desc={}, active={})",
            world.describe(frog),
            world.actors[frog].active,
        );
    }
}

#[test]
fn moor_30_hoodsorcerer_beams_and_flying_hoodstormer_flipbook_flames() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_30").expect("load moor_30");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");

    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }

    // 1. Flying Hoodstormer (`YAM_DebutStic1` / `NIN_m_NewStic`) emits `LaunchAGO(10010)`
    // animated 4x4 flipbook flame puffs (single 0.25x0.25 UV tile, never the full 4x4 sheet).
    let stic = world.find("YAM_DebutStic1").expect("YAM_DebutStic1");
    world.actors[stic].custom_bits &= !((1u64 << 16) | (1u64 << 19));
    world.actors[stic].spo_flags &= !r3_sim::Spo::INVISIBLE;
    let stic_pos = world.actors[stic].position();
    world.actors[ray].set_position(stic_pos + glam::Vec3::new(0.0, -4.0, -2.0));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    let mut saw_flipbook_flame = false;
    for _ in 0..45 {
        world.step(1.0 / 60.0);
        for sp in world.effects.sprites() {
            let du = sp.uv[2] - sp.uv[0];
            let dv = sp.uv[3] - sp.uv[1];
            if du < 0.26 && dv < 0.26 && du > 0.15 {
                saw_flipbook_flame = true;
                break;
            }
        }
        if saw_flipbook_flame {
            break;
        }
    }
    assert!(
        saw_flipbook_flame,
        "Flying Hoodstormer must emit single-cell 4x4 flipbook flame sprites (stic={}, awake={}, bits={:#x}, particles={})",
        world.describe(stic),
        world.awake(stic),
        world.actors[stic].custom_bits,
        world.effects.particles.len(),
    );

    // 2. Hoodsorcerer (`YAM_FinalCagouSorcier` / `MAT_mCagouSorcier`) emits `LaunchAGO(2021)`
    // arcane protection beams + target shield rings when protecting an enemy.
    let sorc = world.find("YAM_FinalCagouSorcier").expect("YAM_FinalCagouSorcier");
    world.actors[sorc].custom_bits &= !((1u64 << 16) | (1u64 << 19));
    world.actors[sorc].spo_flags &= !r3_sim::Spo::INVISIBLE;
    // Wake its protected target(s) in `PersoArray_2` and place Rayman nearby.
    let targets: Vec<_> = world.actors[sorc]
        .mind
        .as_ref()
        .and_then(|m| m.vars.get(2))
        .and_then(|v| match v {
            r3_sim::Value::Array(arr) => Some(arr.iter().filter_map(|x| x.ptr()).collect::<Vec<_>>()),
            _ => None,
        })
        .unwrap_or_default();
    let mut first_target = None;
    for tptr in targets {
        if let Some(tid) = world.actors.iter().position(|a| a.data == tptr) {
            world.actors[tid].custom_bits &= !((1u64 << 16) | (1u64 << 19) | (1u64 << 15) | (1u64 << 13));
            world.actors[tid].spo_flags &= !(r3_sim::Spo::INVISIBLE | 1);
            if first_target.is_none() {
                first_target = Some(tid);
            }
        }
    }
    // Clear Perso_1 trigger gate so the sorcerer wakes immediately in rule[1] -> rule[3] -> rule[2].
    if let Some(m) = world.actors[sorc].mind.as_mut() {
        m.vars[1] = r3_sim::Value::NOBODY;
    }
    let anchor = first_target.map_or_else(|| world.actors[sorc].position(), |tid| world.actors[tid].position());
    let mut saw_beam = false;
    for _ in 0..120 {
        // Aim Rayman at the sorcerer's guarded Hoodlum (`Rayman.?_152` lock target) so the sorcerer protects it.
        if let Some(tid) = first_target {
            let tdata = world.actors[tid].data;
            if let Some(rm) = world.actors[ray].mind.as_mut() {
                if let Some(slot) = rm.vars.get_mut(152) {
                    *slot = r3_sim::Value::Ptr(Some(tdata));
                }
            }
        }
        world.actors[ray].set_position(anchor + glam::Vec3::new(0.0, -4.0, 0.0));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.step(1.0 / 60.0);
        if world.effects.beams.iter().any(|b| b.kind == 2021)
            && world.effects.sprites().iter().any(|s| s.look == r3_sim::effects::TrailLook::Beam)
        {
            saw_beam = true;
            break;
        }
    }
    assert!(
        saw_beam,
        "Hoodsorcerer must emit LaunchAGO(2021) protection beam ribbons & shield aura (sorc={})",
        world.describe(sorc)
    );
}

#[test]
fn swamp_50_arrival_completes_and_restores_player_control() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Swamp_50").expect("load Swamp_50");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");
    let start_pos = world.actors[ray].position();

    for _ in 0..1200 {
        world.step(1.0 / 60.0);
        if !world.cinemascope && (world.actors[ray].custom_bits & (1u64 << 28)) == 0 && world.clock.time_ms > 500 {
            break;
        }
    }
    let end_pos = world.actors[ray].position();
    assert!(
        !world.cinemascope,
        "Swamp_50 arrival cutscene must finish and clear cinemascope (ray={} pos={end_pos:.2}, cines={:?}, de={:?}, oda={:?})",
        world.describe(ray),
        world.cine.active_names(),
        world.find("DeSwamp_30").map(|i| (world.describe(i), world.actors[i].custom_bits)),
        world.find("ODA_Director").map(|i| (world.describe(i), world.actors[i].mind.as_ref().and_then(|m| m.vars.get(190)).cloned())),
    );
    assert!(
        (world.actors[ray].custom_bits & (1u64 << 28)) == 0,
        "Swamp_50 Rayman must release arrival lock bit 29 (bits={:#x})",
        world.actors[ray].custom_bits
    );
    assert!(
        end_pos.distance(start_pos) > 2.5,
        "Rayman must walk cleanly out of the Swamp_50 entrance doorway (start={start_pos:.2}, end={end_pos:.2})"
    );
}

#[test]
fn swamp_51_razoff_swings_continuously_with_shadow_hidden() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Swamp_51").expect("load Swamp_51");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &chars);

    let shadow = world
        .actors
        .iter()
        .position(|a| a.model.as_deref() == Some("NIN_m_BouletShadow") || a.name.contains("BouletShadow"))
        .expect("NIN_m_BouletShadow");
    assert!(!world.actors[shadow].visible(), "BouletShadow template/shadow SPO (flags=0x2) must start hidden");

    let raz = world
        .actors
        .iter()
        .position(|a| a.model.as_deref() == Some("NIN_m_GenBoulet"))
        .expect("NIN_m_GenBoulet");
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut yaw_span_seen = false;
    let mut saw_return_swing = false;
    let mut saw_turn_state = false;
    for _ in 0..1400 {
        world.step(1.0 / 60.0);
        let p = world.actors[raz].position();
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
        let desc = world.describe(raz);
        if desc.contains("rule[6]") {
            saw_turn_state = true;
        }
        if saw_turn_state && desc.contains("rule[1]") {
            saw_return_swing = true;
            yaw_span_seen = true;
            break;
        }
    }
    assert!(!world.actors[shadow].visible(), "NIN_m_BouletShadow must remain hidden so no duplicate Razoff renders");
    let travel = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt();
    assert!(travel > 8.0, "Razoff must swing across the Swamp_51 arena (travel={travel:.2}u)");
    assert!(
        saw_turn_state && saw_return_swing && yaw_span_seen,
        "Razoff must complete his 180° root-rotation turn (rule[6] -> rule[1]) instead of getting stuck (desc={})",
        world.describe(raz)
    );
}

#[test]
fn knaar_10_shock_rocket_triggers_gong_and_cutscene_smashes_wall() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Knaar_10").expect("load Knaar_10");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");

    // Wait for Knaar_10's arrival/opening cutscene to release player control.
    for _ in 0..900 {
        world.step(1.0 / 60.0);
        if !world.cinemascope && (world.actors[ray].custom_bits & (1u64 << 28)) == 0 && world.clock.time_ms > 500 {
            break;
        }
    }

    // 1. Pick up the Shock Rocket powerup near GST_Gong_01, then fire a real Shock Rocket
    //    from in front of the gong archway: it must fly past node[281]'s one-way backface,
    //    detonate on GST_Gong_01, and ring it (`ODA_mGong.rule[2]`, cb33 = 1).
    let gong = world.find("GST_Gong_01").expect("GST_Gong_01");
    let gong_pos = world.actors[gong].position();
    let rocket_can = world
        .actors
        .iter()
        .enumerate()
        .filter(|(_, a)| {
            !a.template
                && a.model.as_deref().is_some_and(|m| m.contains("Powerz"))
                && (a.name.to_ascii_lowercase().contains("missile")
                    || a.name.to_ascii_lowercase().contains("snipe")
                    || a.name.to_ascii_lowercase().contains("roq")
                    || a.name.to_ascii_lowercase().contains("rock")
                    || a.mind.as_ref().and_then(|m| m.vars.first()).is_some_and(|v| v.int() == 3))
        })
        .min_by(|(_, a), (_, b)| a.position().distance_squared(gong_pos).total_cmp(&b.position().distance_squared(gong_pos)))
        .map(|(i, _)| i)
        .unwrap_or_else(|| {
            let names: Vec<_> = world
                .actors
                .iter()
                .filter(|a| !a.template && (a.model.as_deref().is_some_and(|m| m.contains("Power")) || a.name.contains("Power")))
                .map(|a| format!("{}({:?}, v0={:?})", a.name, a.model, a.mind.as_ref().and_then(|m| m.vars.first())))
                .collect();
            panic!("Shock Rocket powerup not found in Knaar_10; candidates={names:?}");
        });
    world.actors[rocket_can].custom_bits &= !((1u64 << 16) | (1u64 << 19));
    world.actors[rocket_can].spo_flags &= !r3_sim::Spo::INVISIBLE;
    let can_pos = world.actors[rocket_can].position();
    world.actors[ray].set_position(can_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for _ in 0..90 {
        world.step(1.0 / 60.0);
        if world.hud_snapshot().powerup_kind == Some(3) {
            break;
        }
    }
    assert_eq!(
        world.hud_snapshot().powerup_kind,
        Some(3),
        "touching {} must equip Shock Rocket powerup (kind=3)",
        world.actors[rocket_can].name
    );

    let launch_pos = glam::Vec3::new(-188.0, 103.5, -196.4);
    let aim = (gong_pos - (launch_pos + glam::Vec3::Z * 1.2)).normalize();
    world.actors[ray].set_position(launch_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].face(glam::Vec3::new(aim.x, aim.y, 0.0).normalize());
    let shoot_key = world.controls.key_for("Key_Tirer").expect("Key_Tirer");
    let mut gong_rung = false;
    let mut rocket_seen = false;
    let mut min_dist = f32::INFINITY;
    let mut last_rocket_desc = String::new();
    for t in 0..240 {
        if t == 4 || t == 40 {
            world.input.keys.insert(shoot_key);
        }
        if t == 10 || t == 46 {
            world.input.keys.remove(&shoot_key);
        }
        world.sync_camera(launch_pos - glam::Vec3::new(aim.x, aim.y, 0.0).normalize() * 4.0 + glam::Vec3::Z * 2.0, aim);
        world.step(1.0 / 60.0);
        if let Some(r) = world.shock_rocket_actor() {
            rocket_seen = true;
            let pos = world.actors[r].position();
            min_dist = min_dist.min(pos.distance(gong_pos));
            last_rocket_desc = format!("{} at {pos:.2}", world.describe(r));
            // Right-handed CPA basis where local -Y points along `dir` toward the gong.
            let dir = (gong_pos - pos).normalize_or(aim);
            let y = -dir;
            let x = glam::Vec3::Z.cross(dir).normalize_or(glam::Vec3::X);
            let z = x.cross(y).normalize_or(glam::Vec3::Z);
            world.actors[r].transform = glam::Mat4::from_cols(
                x.extend(0.0),
                y.extend(0.0),
                z.extend(0.0),
                pos.extend(1.0),
            );
        }
        if (world.actors[gong].custom_bits & (1u64 << 32)) != 0 || world.describe(gong).contains("rule[2]") {
            gong_rung = true;
            break;
        }
    }
    world.input.keys.remove(&shoot_key);
    assert!(
        gong_rung,
        "Shock Rocket must fly past the archway backface and ring GST_Gong_01 (rocket_seen={rocket_seen}, min_dist={min_dist:.2}, last_rocket={last_rocket_desc}, gong={}, ray={})",
        world.describe(gong),
        world.describe(ray),
    );

    // 2. Knaaren wall-smash cutscene (`OLP_MultiCineKnaar_1` -> `cine_kna10_01..03`)
    //    must animate cutscene-linked wall SPOs (`nodes 163..172`) out of the archway.
    let wall_nodes: Vec<usize> = (163..=172).collect();
    let initial_pos: Vec<glam::Vec3> = wall_nodes
        .iter()
        .map(|&n| {
            let sid = world.spo_for_node(n).expect("cutscene wall block must be registered as SPO");
            world.spos[sid].world.w_axis.truncate()
        })
        .collect();
    let multicine = world.find("OLP_MultiCineKnaar_1").expect("OLP_MultiCineKnaar_1");
    // Wake the wall-smash cutscene trigger referenced by OLP_MultiCineKnaar_1 (e.g. GenDetecteRay)
    // and walk Rayman onto it so cine_kna10_01 -> cine_kna10_02 -> cine_kna10_03 plays end-to-end.
    let trigger_actor = world.actors[multicine]
        .mind
        .as_ref()
        .and_then(|m| {
            m.vars.iter().find_map(|v| {
                let p = v.ptr()?;
                world.actors.iter().position(|a| a.data == p && a.name.contains("Detect"))
            })
        })
        .unwrap_or(multicine);
    let trigger_pos = world.actors[trigger_actor].position();
    world.actors[ray].set_position(trigger_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    if let Some(globox) = world.actors.iter().position(|a| !a.template && a.name.to_ascii_lowercase().contains("globox")) {
        world.actors[globox].set_position(trigger_pos);
        world.actors[globox].prev_transform = world.actors[globox].transform;
    }
    world.actors[trigger_actor].custom_bits |= 1u64 << 32; // cb33: detector triggered
    let mut moved_blocks = 0;
    for _ in 0..1800 {
        world.step(1.0 / 60.0);
        moved_blocks = wall_nodes
            .iter()
            .zip(&initial_pos)
            .filter(|&(&n, &p0)| {
                let sid = world.spo_for_node(n).unwrap();
                world.spos[sid].world.w_axis.truncate().distance(p0) > 1.0
            })
            .count();
        if moved_blocks == wall_nodes.len() && !world.cinemascope {
            break;
        }
    }
    assert_eq!(
        moved_blocks,
        wall_nodes.len(),
        "Knaaren wall-smash cutscene must smash all 10 wall blocks 163..172 out of the archway (moved={moved_blocks}/10, mc={}, trig={} at {trigger_pos:.1}, cines={:?})",
        world.describe(multicine),
        world.actors[trigger_actor].name,
        world.cine.active_names()
    );
}

#[test]
fn tower_10_hrolk_gore02_walks_upright_and_fires_subanim_projectiles() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let beh_str = |p: r3_data::level::memory::Ptr| {
        ai.behavior_ref(p).map_or_else(|| format!("{p}"), |r| format!("{}[{}]", if r.reflex { "reflex" } else { "rule" }, r.index))
    };
    let ray = world.actors.iter().position(|a| a.name == "Rayman").unwrap();
    let gore02: Vec<usize> = world
        .actors
        .iter()
        .enumerate()
        .filter(|(_, a)| a.name.starts_with("PSY_NIN_m_Hrolk_gore02_"))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(gore02.len(), 3, "expected 3 gore02 Hrolks in Tower_10");

    // Step past intro cutscene, place Rayman inside the gore02 arena, and wake
    // all 3 Hrolks (clearing hibernate bits + setting cb33).
    for _ in 0..300 {
        world.step(1.0 / 60.0);
    }
    world.actors[ray].set_position(glam::Vec3::new(-18.0, 78.0, 0.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].speed = glam::Vec3::ZERO;
    for &h in &gore02 {
        world.actors[h].custom_bits &= !0x0001_a000;
        world.actors[h].custom_bits |= 1u64 << 32;
    }
    world.actors[ray].custom_bits |= 1u64 << 32;

    let mut fired_projectiles = 0usize;
    let mut ever_subanim = false;
    let mut reached_combat = vec![false; gore02.len()];
    for _ in 0..900 {
        world.step(1.0 / 60.0);
        for (idx, &h) in gore02.iter().enumerate() {
            let r = world.actors[h].mind.as_ref().and_then(|m| m.rule).map(&beh_str);
            if matches!(r.as_deref(), Some("rule[5]" | "rule[2]" | "rule[6]")) {
                reached_combat[idx] = true;
            }
            if !world.actors[h].sub_anims.is_empty() {
                ever_subanim = true;
            }
        }
        let active_projs = world
            .actors
            .iter()
            .filter(|a| a.active && !a.template && a.model.as_deref() == Some("YAM_CagProjectile"))
            .count();
        fired_projectiles = fired_projectiles.max(active_projs);
    }
    for (idx, &h) in gore02.iter().enumerate() {
        let a = &world.actors[h];
        let zup = a.rotation().z_axis;
        assert!(reached_combat[idx], "{} never exited spawn walk-in rule[1]: pos={:.2} zup={:.2}", a.name, a.position(), zup);
        assert!(zup.z > 0.95, "{} tipped over / folded: z_axis={zup:.3}", a.name);
    }
    assert!(ever_subanim, "Hrolk never started an attack sub-animation");
    assert!(fired_projectiles > 0, "Hrolk never fired YAM_CagProjectile via sub-animation UserEvent(0)");
}

#[test]
fn tower_10_climbing_grate_cannot_clip_into_overhead_pocket() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.find("Rayman").unwrap();
    for _ in 0..300 {
        world.step(1.0 / 60.0);
    }

    // 1. Jumping up (straight and angled toward the wall) from the Sector 212
    // climbing grate (`node=213`, z=4..9.6) must stay in Sector 212, bump its
    // sloped ceiling cleanly, and NEVER land on Sector 237's non-adjacent
    // overlapping floor (`node=238`, z=12.36).
    for vel in [glam::Vec3::new(0.0, 0.0, 14.0), glam::Vec3::new(4.0, 2.0, 14.0)] {
        world.actors[ray].set_position(glam::Vec3::new(3.5, -76.0, 9.2));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.actors[ray].current_sector = Some(212);
        world.actors[ray].speed = vel;
        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        let end = world.actors[ray].position();
        assert_eq!(world.actors[ray].current_sector, Some(212), "must stay in Sector 212 during grate jump (vel={vel:?})");
        assert!(end.z < 5.0, "Rayman got trapped in the overhead Sector 237 pocket at {end:.2} (vel={vel:?})");
    }

    // 2. Conversely, walking inside Sector 237 toward its overlapping corner
    // `(3.0, -76.2, 12.4)` keeps Rayman in Sector 237 on `node=238`'s floor
    // instead of dropping through or colliding with Sector 212's ceiling.
    world.actors[ray].set_position(glam::Vec3::new(10.0, -78.0, 12.6));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].current_sector = Some(237);
    world.actors[ray].speed = glam::Vec3::ZERO;
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    let dir_to_corner = glam::Vec3::new(-1.0, 0.25, 0.0).normalize();
    world.input.stick = [0.0, 1.0];
    world.input.world_stick = dir_to_corner;
    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    let pos237 = world.actors[ray].position();
    assert_eq!(world.actors[ray].current_sector, Some(237), "walking in Sector 237 overlap must stay in Sector 237 (pos={pos237:.2})");
    assert!(pos237.z > 11.0 && pos237.z < 13.5, "Rayman must stay standing on Sector 237's floor (pos={pos237:.2})");
}

#[test]
fn moor_19_celoche_fish_standoff_and_guided_torpedo_damages_boss() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_19").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let beh_str = |p: r3_data::level::memory::Ptr| {
        ai.behavior_ref(p).map_or_else(|| format!("{p}"), |r| format!("{}[{}]", if r.reflex { "reflex" } else { "rule" }, r.index))
    };
    let ray = world.actors.iter().position(|a| a.name == "Rayman").unwrap();
    let celo = world.actors.iter().position(|a| a.name == "XAP_Celoche").unwrap();
    let sub = world.actors.iter().position(|a| a.model.as_deref() == Some("SET_mSubCagCeloche")).unwrap();
    let plonge = world.actors.iter().position(|a| a.name == "XAP_GenDetecteRay_Plonge").unwrap();
    let ray_ch = chars.characters.iter().find(|c| c.node == world.actors[ray].node).unwrap();

    let p10 = world.actors[celo]
        .mind
        .as_ref()
        .and_then(|m| m.vars.get(10))
        .and_then(|v| v.ptr())
        .and_then(|p| world.actors.iter().position(|a| a.data == p));
    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }
    world.actors[plonge].custom_bits |= 1u64 << 32;
    let arena_wp = world.waypoints.iter().find(|(p, _)| p.offset == 0x10c2a4).map(|(_, w)| w.position).unwrap();
    world.actors[ray].set_position(arena_wp);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    for _ in 0..80 {
        world.step(1.0 / 60.0);
    }
    let jump_key = world.controls.key_for("Key_Sauter").unwrap();
    world.input.keys.insert(jump_key);
    world.step(1.0 / 60.0);
    world.input.keys.remove(&jump_key);
    for _ in 0..130 {
        world.step(1.0 / 60.0);
    }
    if let Some(p10i) = p10 {
        world.actors[p10i].custom_bits |= 1u64 << 32;
    }
    for _ in 0..1000 {
        world.step(1.0 / 60.0);
        let sr = world.actors[sub].mind.as_ref().and_then(|m| m.rule).map(&beh_str);
        if sr.as_deref() == Some("rule[2]") {
            break;
        }
    }

    let init_celo_hp = world.actors[celo].hit_points;
    let init_ray_hp = world.actors[ray].hit_points;
    let mut dodge_cd = 0usize;
    let mut saw_zero_grav_dodge = false;
    let mut min_sub_dz_while_grounded = f32::MAX;
    for f in 0..900 {
        let rpos = world.actors[ray].position();
        let cpos = world.actors[celo].position();
        let to_celo = (cpos - rpos).truncate().normalize_or_zero().extend(0.0);
        let side = glam::Vec3::new(-to_celo.y, to_celo.x, 0.0);
        world.input.world_stick = if (f / 80) % 2 == 0 { (to_celo * 0.3 + side * 0.95).normalize() } else { (to_celo * 0.3 - side * 0.95).normalize() };
        world.input.stick = [0.0, 1.0];
        let near_torp = world.actors.iter().any(|a| {
            a.active
                && !a.template
                && a.model.as_deref() == Some("SET_mTargetTorpedo")
                && a.position().distance(rpos) < 6.5
                && a.mind.as_ref().and_then(|m| m.rule).map(&beh_str).is_some_and(|s| s == "rule[2]" || s == "rule[6]")
        });
        if near_torp && dodge_cd == 0 {
            world.input.keys.insert(jump_key);
            dodge_cd = 120;
        } else {
            world.input.keys.remove(&jump_key);
            dodge_cd = dodge_cd.saturating_sub(1);
        }
        world.step(1.0 / 60.0);
        let ray_st = world.actors[ray].state.and_then(|s| ray_ch.states.get(&s)).map(|s| s.index);
        if ray_st == Some(113) {
            saw_zero_grav_dodge = true;
        }
        if world.actors[ray].motion.on_ground {
            let dz = world.actors[sub].position().z - world.actors[ray].position().z;
            min_sub_dz_while_grounded = min_sub_dz_while_grounded.min(dz);
        }
    }
    assert!(saw_zero_grav_dodge, "Rayman must chain into zero-gravity state 113 before NO_AI freezes him on dodge");
    assert!(
        min_sub_dz_while_grounded > 14.0,
        "SET_mSubCagCeloche must stay high above Rayman instead of sinking into his face (min dz={min_sub_dz_while_grounded:.2})"
    );
    assert_eq!(world.actors[ray].hit_points, init_ray_hp, "Rayman should dodge incoming torpedoes cleanly");
    assert!(
        world.actors[celo].hit_points < init_celo_hp,
        "Guided dodged torpedo must hit XAP_Celoche and deal damage ({init_celo_hp} -> {})",
        world.actors[celo].hit_points
    );
}

#[test]
fn flash_30_steep_slide_chute_glides_without_sticking() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "flash_30").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    // Wait until level-entry arrival (`rule[61]`) finishes and Rayman has control.
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
            && world.clock.frame > 30
        {
            break;
        }
    }
    // Locate a steep (~65°) SLIDE triangle near the user's screenshot (155.5, -359.1, -107.8).
    let col = r3_data::level::collision::Collision::read(&level).unwrap();
    let ref_pt = glam::Vec3::new(155.5, -359.1, -107.8);
    let mut best_tri: Option<(glam::Vec3, glam::Vec3, f32)> = None;
    for inst in &col.instances {
        let Some(mesh) = col.meshes.get(&inst.mesh) else { continue };
        let m = glam::Mat4::from_cols_array_2d(&inst.transform);
        for g in &mesh.triangles {
            let flags = g.material.and_then(|p| col.materials.get(&p)).and_then(|mt| mt.collide).map_or(0, |c| c.flags);
            if flags & r3_data::level::collision::flags::SLIDE == 0 {
                continue;
            }
            for (ti, t) in g.triangles.iter().enumerate() {
                let a = m.transform_point3(glam::Vec3::from(mesh.vertices[t[0] as usize]));
                let b = m.transform_point3(glam::Vec3::from(mesh.vertices[t[1] as usize]));
                let c = m.transform_point3(glam::Vec3::from(mesh.vertices[t[2] as usize]));
                let n = g
                    .normals
                    .get(ti)
                    .map(|v| m.transform_vector3(glam::Vec3::from(*v)).normalize_or_zero())
                    .unwrap_or_else(|| (b - a).cross(c - a).normalize_or_zero());
                if n.z > 0.2 && n.z < 0.7 {
                    let mid = (a + b + c) / 3.0;
                    let d = mid.distance(ref_pt);
                    if best_tri.is_none_or(|(_, _, bd)| d < bd) {
                        best_tri = Some((mid, n, d));
                    }
                }
            }
        }
    }
    let (mid, n, _) = best_tri.expect("Flash_30 must have a steep SLIDE chute triangle");
    let drop_pt = mid + n * 0.9;
    world.actors[ray].set_position(drop_pt);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].speed = glam::Vec3::ZERO;

    let mut entered_slide_rule = false;
    let mut saw_slide_ground = false;
    let mut rules_seen = Vec::new();
    for _ in 0..150 {
        world.step(1.0 / 60.0);
        if world.actors[ray]
            .motion
            .report
            .ground
            .is_some_and(|g| g.flags & r3_data::level::collision::flags::SLIDE != 0)
        {
            saw_slide_ground = true;
        }
        if let Some(r) = world.actors[ray].mind.as_ref().and_then(|m| m.rule) {
            if let Some(b) = ai.behavior_ref(r) {
                if !b.reflex {
                    if rules_seen.last() != Some(&b.index) {
                        rules_seen.push(b.index);
                    }
                    if b.index == 29 {
                        entered_slide_rule = true;
                    }
                }
            }
        }
    }
    let end = world.actors[ray].position();
    assert!(saw_slide_ground, "Rayman must register ground contact on Flash_30's steep SLIDE chute (mid={mid:.1?}, n={n:.2?}, end={end:.1?}, rules={rules_seen:?})");
    assert!(entered_slide_rule, "Rayman must enter YLT_RaymanModel.rule[29] slide state on Flash_30 chute (rules={rules_seen:?}, start={drop_pt:.1?}, end={end:.1?})");
    assert!(
        drop_pt.z - end.z > 10.0,
        "Rayman must glide all the way down the first Flash_30 chute (both 65° and 39° halves) without sticking (start z={:.2}, end z={:.2}, rules={rules_seen:?})",
        drop_pt.z,
        end.z
    );

    // Also verify the second Flash_30 SLIDE chute (`x ≈ 125 -> 142`, `z ≈ -98 -> -113`) glides cleanly.
    let drop2 = glam::Vec3::new(126.2, -339.0, -97.7);
    world.actors[ray].set_position(drop2);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].speed = glam::Vec3::ZERO;
    let mut peak_slide_speed = 0.0f32;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        peak_slide_speed = peak_slide_speed.max(world.actors[ray].speed.length());
    }
    let end2 = world.actors[ray].position();
    assert!(
        drop2.z - end2.z > 12.0 && peak_slide_speed > 10.0,
        "Rayman must glide briskly down Flash_30's second chute without sticking (start={drop2:.2?}, end={end2:.2?}, peak_v={peak_slide_speed:.2})"
    );
}

#[test]
fn flash_30_illusory_fake_wall_has_no_collision_from_room_3() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "flash_30").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
            && world.clock.frame > 30
        {
            break;
        }
    }

    // Room 3 (`Sector 108`) omits `Sector 121` (`node=122`, the illusory wall
    // at `y = -474.6`, `x = 73.7..80.9`, `z = -58.6..-50.7`) from `collision_sectors`.
    let start = glam::Vec3::new(77.0, -471.5, -56.5);
    let sec = world.sector_at(start);
    assert_eq!(sec, Some(108));
    let allowed = world.collision.allowed_sectors(sec).map(|s| s.to_vec());
    let mut contacts = Vec::new();
    world
        .collision
        .contacts_in_sectors(Some(ray), allowed.as_deref(), glam::Vec3::new(77.0, -474.5, -55.5), 0.9, 0.02, &mut contacts);
    assert!(
        contacts.is_empty(),
        "Flash_30 illusory wall node 122 (Sector 121) must not collide from Sector 108, got {contacts:?}"
    );

    // Propel Rayman straight through the illusory wall into the secret exit corridor (`y < -478`).
    world.actors[ray].set_position(start);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].motion.overrides.set_flag(r3_sim::dynamics::mech::GRAVITY, false);
    for _ in 0..80 {
        world.actors[ray].motion.imposed = r3_sim::dynamics::Request::world(glam::Vec3::new(0.0, -10.0, 0.0));
        world.step(1.0 / 60.0);
    }
    let end = world.actors[ray].position();
    assert!(
        end.y < -478.0,
        "Rayman must pass straight through Flash_30's illusory wall at y=-474.6 into the secret corridor (end={end:.2?}, wall={:?})",
        world.actors[ray].motion.report.wall
    );
}

#[test]
fn intro_15_cutscene_restores_ai_and_kills_boat_hoodlums() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "intro_15").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &chars);
    let b1 = world.find("FRG_BaffeSimple_01").expect("FRG_BaffeSimple_01");
    let b2 = world.find("FRG_BaffeSimple_02").expect("FRG_BaffeSimple_02");
    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }
    // Start and complete `cine_intro15_03c`, whose end_comport switches both
    // boat Hoodlums to `ODA_mBaffeSimple.rule[6]` (`KillPerso(Me)`).
    world.start_cine("cine_intro15_03c");
    assert!(world.cine.is_playing("cine_intro15_03c"));
    world.end_cine("cine_intro15_03c");
    for _ in 0..10 {
        world.step(1.0 / 60.0);
    }
    assert!(
        !world.actors[b1].active && !world.actors[b2].active,
        "FRG_BaffeSimple_01 & 02 must be killed after cine_intro15_03c ends (active={}, {})",
        world.actors[b1].active,
        world.actors[b2].active
    );
}

#[test]
fn intro_20_overhead_ceiling_vine_climbs_to_end() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "intro_20").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
            && world.clock.frame > 30
        {
            break;
        }
    }
    let col = r3_data::level::collision::Collision::read(&level).unwrap();
    let mut vine_pts = Vec::new();
    for inst in &col.instances {
        let Some(mesh) = col.meshes.get(&inst.mesh) else { continue };
        let m = glam::Mat4::from_cols_array_2d(&inst.transform);
        for g in &mesh.triangles {
            let flags = g.material.and_then(|p| col.materials.get(&p)).and_then(|mt| mt.collide).map_or(0, |c| c.flags);
            if flags & r3_data::level::collision::flags::HANGABLE_CEILING == 0 {
                continue;
            }
            for (ti, t) in g.triangles.iter().enumerate() {
                let a = m.transform_point3(glam::Vec3::from(mesh.vertices[t[0] as usize]));
                let b = m.transform_point3(glam::Vec3::from(mesh.vertices[t[1] as usize]));
                let c = m.transform_point3(glam::Vec3::from(mesh.vertices[t[2] as usize]));
                let n = g
                    .normals
                    .get(ti)
                    .map(|v| m.transform_vector3(glam::Vec3::from(*v)).normalize_or_zero())
                    .unwrap_or_else(|| (b - a).cross(c - a).normalize_or_zero());
                if n.z < -0.2 {
                    let mid = (a + b + c) / 3.0;
                    if (mid.x - (-153.8)).abs() < 25.0 && (mid.y - 80.0).abs() < 30.0 {
                        vine_pts.push(mid);
                    }
                }
            }
        }
    }
    assert!(!vine_pts.is_empty(), "intro_20 must have HANGABLE_CEILING vine near (-153.8, 80)");
    // Follow the actual curved `intro_20` ceiling vine centerline around the rock
    // notch at y≈82 (`(-158.5, 92) -> (-158.5, 81.5) -> (-160.2, 77.5) -> (-162.8, 74) -> (-163.0, 64)`).
    let waypoints = [
        glam::Vec2::new(-158.5, 81.5),
        glam::Vec2::new(-160.2, 77.5),
        glam::Vec2::new(-162.8, 74.0),
        glam::Vec2::new(-163.0, 64.0),
    ];
    let start_xy = glam::Vec2::new(-158.5, 92.0);
    let target_xy = *waypoints.last().unwrap();
    let dir0 = (waypoints[0] - start_xy).normalize().extend(0.0);
    let vine_hit = world
        .collision
        .ray_where(
            glam::Vec3::new(start_xy.x, start_xy.y, 74.0),
            glam::Vec3::new(start_xy.x, start_xy.y, 84.0),
            true,
            |f| f & r3_data::level::collision::flags::HANGABLE_CEILING != 0,
        )
        .expect("ray hit under vine start");
    let ray_model = world.actors[ray].mind.as_ref().unwrap().model;
    let r3 = ai.models[&ray_model].rules[3].at;
    world.change_comport(ray, Some(Some(r3)), None);
    world.actors[ray].set_position(glam::Vec3::new(start_xy.x, start_xy.y, vine_hit.point.z - 2.65));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].face(dir0);
    world.actors[ray].speed = glam::Vec3::new(0.0, 0.0, 1.0);
    world.input.stick = [0.0, 1.0];
    world.input.world_stick = dir0;

    let mut climbed_z_max = f32::MIN;
    let mut best_dist_to_end = f32::MAX;
    let mut wp_idx = 0usize;
    for _ in 0..600 {
        let p = world.actors[ray].position();
        if wp_idx + 1 < waypoints.len() && (p.truncate() - waypoints[wp_idx]).length() < 1.2 {
            wp_idx += 1;
        }
        let aim = (waypoints[wp_idx] - p.truncate()).normalize_or_zero().extend(0.0);
        if aim != glam::Vec3::ZERO {
            world.input.world_stick = aim;
        }
        world.step(1.0 / 60.0);
        let p = world.actors[ray].position();
        climbed_z_max = climbed_z_max.max(p.z);
        best_dist_to_end = best_dist_to_end.min((p.truncate() - target_xy).length());
    }
    assert!(
        best_dist_to_end < 2.0 && climbed_z_max > 79.8,
        "Rayman must climb the rising intro_20 ceiling vine all the way to its high end (max_z={climbed_z_max:.2}, best_dist={best_dist_to_end:.2}, cur={:.1?})",
        world.actors[ray].position()
    );
}

#[test]
fn wood_19_sideways_camera_ladder_top_vaults_onto_ledge() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_19").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
            && world.clock.frame > 30
        {
            break;
        }
    }
    let col = r3_data::level::collision::Collision::read(&level).unwrap();
    let ladder_mask = r3_data::level::collision::flags::CLIMBABLE_WALL | r3_data::level::collision::flags::WALL;
    let mut ladder_hit: Option<(glam::Vec3, glam::Vec3, f32)> = None;
    for inst in &col.instances {
        let Some(mesh) = col.meshes.get(&inst.mesh) else { continue };
        let m = glam::Mat4::from_cols_array_2d(&inst.transform);
        for g in &mesh.triangles {
            let flags = g.material.and_then(|p| col.materials.get(&p)).and_then(|mt| mt.collide).map_or(0, |c| c.flags);
            if flags & ladder_mask != ladder_mask {
                continue;
            }
            for (ti, t) in g.triangles.iter().enumerate() {
                let a = m.transform_point3(glam::Vec3::from(mesh.vertices[t[0] as usize]));
                let b = m.transform_point3(glam::Vec3::from(mesh.vertices[t[1] as usize]));
                let c = m.transform_point3(glam::Vec3::from(mesh.vertices[t[2] as usize]));
                let n = g
                    .normals
                    .get(ti)
                    .map(|v| m.transform_vector3(glam::Vec3::from(*v)).normalize_or_zero())
                    .unwrap_or_else(|| (b - a).cross(c - a).normalize_or_zero());
                if n.z.abs() < 0.3 {
                    let mid = (a + b + c) / 3.0;
                    if ladder_hit.is_none_or(|(_, _, hi)| mid.z > hi) {
                        ladder_hit = Some((mid, n, mid.z));
                    }
                }
            }
        }
    }
    let (top_mid, normal, top_z) = ladder_hit.expect("wood_19 must have a climbable ladder");
    let into_wall = glam::Vec3::new(-normal.x, -normal.y, 0.0).normalize();
    let sideways = glam::Vec3::new(-into_wall.y, into_wall.x, 0.0);
    // Start in air (`rule[3]`) 3.5u below the top of the ladder facing into it so
    // Rayman immediately latches onto `rule[69]`, then rotate camera/world_stick
    // 90° sideways while climbing up to the top ledge!
    let ray_model = world.actors[ray].mind.as_ref().unwrap().model;
    let r3 = ai.models[&ray_model].rules[3].at;
    world.change_comport(ray, Some(Some(r3)), None);
    let start_pos = glam::Vec3::new(top_mid.x + normal.x * 0.85, top_mid.y + normal.y * 0.85, top_z - 3.5);
    world.actors[ray].set_position(start_pos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].face(into_wall);
    world.input.stick = [0.0, 1.0];
    world.input.world_stick = into_wall;

    let mut climbed = false;
    let mut landed_on_top = false;
    let mut max_z = start_pos.z;
    // Remove ladder debug print now that it passes!
    for _ in 0..240 {
        let on_ladder = world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .is_some_and(|b| !b.reflex && matches!(b.index, 48 | 69));
        if on_ladder {
            climbed = true;
            world.input.world_stick = sideways;
        }
        world.step(1.0 / 60.0);
        let p = world.actors[ray].position();
        max_z = max_z.max(p.z);
        if climbed && !on_ladder && world.actors[ray].motion.on_ground && p.z >= top_z {
            landed_on_top = true;
            world.input.stick = [0.0, 0.0];
            world.input.world_stick = glam::Vec3::ZERO;
        }
    }
    let end_pos = world.actors[ray].position();
    assert!(climbed, "Rayman must grab the wood_19 ladder (max_z={max_z:.2}, end={end_pos:.2?})");
    assert!(
        landed_on_top && end_pos.z >= top_z,
        "Rayman must vault onto and stand on the top ledge of the ladder even with a sideways camera (top_z={top_z:.2}, max_z={max_z:.2}, landed={landed_on_top}, end={end_pos:.2?})"
    );
}

#[test]
fn wood_10_fist_charge_loops_loaded_sound_and_stops_on_release() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    // Wait until level-entry arrival (`rule[61]`) finishes!
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.clock.frame > 40
            && world.cine.active_names().is_empty()
            && world.actors[ray]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| ai.behavior_ref(r))
                .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
        {
            break;
        }
    }
    let shoot_key = world.controls.key_for("Action_Tirer").or_else(|| world.controls.key_for("Key_Tirer")).unwrap();
    let mut saw_loading = false;
    let mut saw_loaded_loop = false;
    let mut saw_stop_loading = false;
    let mut saw_stop_loaded = false;
    let mut all_events = Vec::new();
    let mut sub_history = Vec::new();

    // Hold Shoot for 4s (240 frames) so wind-up (`sub_anim[3]`, 120f @ 60fps = 2s)
    // transitions into full-charge hold (`sub_anim[4]`).
    world.sound.take_commands();
    world.input.keys.insert(shoot_key);
    for _ in 0..240 {
        world.step(1.0 / 60.0);
        let cur_subs: Vec<u32> = world.actors[ray].sub_anims.iter().map(|s| s.index).collect();
        if sub_history.last() != Some(&cur_subs) {
            sub_history.push(cur_subs);
        }
        for cmd in world.sound.take_commands() {
            if let r3_sim::SoundCommand::Play { event_id, .. } = cmd {
                all_events.push(event_id);
                match event_id {
                    0x003f_0019 => saw_loading = true,
                    0x003f_001a => saw_loaded_loop = true,
                    0x003f_001c => saw_stop_loading = true,
                    _ => {}
                }
            }
        }
    }
    // Release Shoot to fire the charged fist: Stop_RFb_FistLoaded01 must emit.
    world.input.keys.remove(&shoot_key);
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        for cmd in world.sound.take_commands() {
            if let r3_sim::SoundCommand::Play { event_id, .. } = cmd {
                all_events.push(event_id);
                match event_id {
                    0x003f_001b => saw_stop_loaded = true,
                    0x003f_001c => saw_stop_loading = true,
                    _ => {}
                }
            }
        }
    }
    assert!(saw_loading, "Charging fist must emit Play_RFr_FistLoading01 (0x3f0019); subs={sub_history:?}");
    assert!(saw_stop_loading, "Wind-up sub-anim exit must emit Stop_RFr_FistLoading01 (0x3f001c); subs={sub_history:?}");
    assert!(saw_loaded_loop, "Full-charge hold sub-anim enter must emit looping Play_RFb_FistLoaded01 (0x3f001a); subs={sub_history:?}, events={all_events:#x?}");
    assert!(saw_stop_loaded, "Releasing charged fist must emit Stop_RFb_FistLoaded01 (0x3f001b); subs={sub_history:?}");
}

#[test]
fn wood_10_plum_throw_launches_toward_magnet() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    let plum = world.find("BEN_Laprune").expect("Wood_10 BEN_Laprune");
    let magnet = world.find("BEN_plum_magnet").expect("Wood_10 BEN_plum_magnet");
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        if world.clock.frame > 40
            && world.cine.active_names().is_empty()
            && world.actors[ray]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| ai.behavior_ref(r))
                .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
        {
            break;
        }
    }
    let mpos = world.actors[magnet].position();
    // Knock the hanging plum (`rule[3]`) down by sending it a fist hit collider
    // (same as Rayman punching it off the tree branch!), then wait for it to land.
    let plum_pos0 = world.actors[plum].position();
    let plum_ground = world
        .collision
        .ray(glam::Vec3::new(mpos.x - 8.0, mpos.y - 4.0, mpos.z + 5.0), glam::Vec3::new(mpos.x - 8.0, mpos.y - 4.0, mpos.z - 25.0), true)
        .map(|h| h.point + glam::Vec3::Z * 0.8)
        .unwrap_or(plum_pos0);
    // Put Rayman right into carrying the grounded plum (`YLT rule[32]` with `?_176 = plum`,
    // `NIK_mPlum rule[3]` + `reflex[1]` + `bit 56 = 1`), wait 15 ticks so Rayman is
    // holding it steadily facing `BEN_plum_magnet`, then press Shoot (`Action_Tirer`)
    // to throw it and verify the same-tick `FixePositionPerso` + `ImposeAbsoluteSpeed(JumpImpulsion)`
    // launches the plum cleanly toward the magnet instead of dropping it!
    let plum_ptr = world.actors[plum].data;
    let plum_model = world.actors[plum].mind.as_ref().unwrap().model;
    let plum_ref1 = ai.models[&plum_model].reflexes[1].at;
    let ray_model = world.actors[ray].mind.as_ref().unwrap().model;
    let carry_rule = ai.models[&ray_model].rules[32].at;
    let plum_r3 = ai.models[&plum_model].rules[3].at;
    world.actors[plum].custom_bits &= !(1u64 << 13 | 1u64 << 15 | 1u64 << 16);
    world.actors[plum].custom_bits |= 1u64 << 55;
    world.change_comport(plum, Some(Some(plum_r3)), Some(Some(plum_ref1)));
    let ppos = plum_ground;
    let to_mag = (mpos - ppos).truncate().normalize().extend(0.0);
    world.actors[ray].set_position(ppos);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].face(to_mag);
    if let Some(m) = world.actors[ray].mind.as_mut() {
        m.vars[167] = r3_sim::Value::Ptr(Some(plum_ptr));
    }
    world.change_comport(ray, Some(Some(carry_rule)), None);
    let shoot_key = world.controls.key_for("Action_Tirer").or_else(|| world.controls.key_for("Key_Tirer")).unwrap();
    for _ in 0..25 {
        world.step(1.0 / 60.0);
    }
    let start_plum = world.actors[plum].position();
    world.input.keys.insert(shoot_key);
    world.step(1.0 / 60.0);
    world.step(1.0 / 60.0);
    world.input.keys.remove(&shoot_key);
    let mut max_speed = 0.0f32;
    let mut min_dist_to_mag = start_plum.distance(mpos);
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        max_speed = max_speed.max(world.actors[plum].speed.length());
        min_dist_to_mag = min_dist_to_mag.min(world.actors[plum].position().distance(mpos));
    }
    assert!(
        max_speed > 5.0,
        "Throwing carried plum must impart real launch velocity instead of dropping (max_speed={max_speed:.2}, ray_rule={:?}, plum_rule={:?})",
        world.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)),
        world.actors[plum].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)),
    );
    assert!(
        min_dist_to_mag < start_plum.distance(mpos) - 2.0,
        "Thrown plum must travel toward BEN_plum_magnet (start_d={:.2}, min_d={min_dist_to_mag:.2})",
        start_plum.distance(mpos)
    );
}

#[test]
fn wood_50_boss_rocket_hitbox_stomper_qol_and_wave2_progression() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_50").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);

    let lock = world.find("LAU_mGenLockMastercag_I1").expect("LAU_mGenLockMastercag_I1");
    let lock_r = world.actors[lock]
        .zones
        .as_ref()
        .unwrap()
        .set
        .zones[r3_data::level::collision::ZoneKind::Zde as usize]
        .iter()
        .flatten()
        .filter_map(|s| match *s {
            r3_sim::zones::Shape::Sphere { radius, .. } => Some(radius),
            _ => None,
        })
        .fold(0.0f32, f32::max);
    assert!(lock_r >= 3.8, "Master Kaag cockpit lock ZDE radius should be enlarged (>= 3.8, got {lock_r})");

    let stomp = world.find("LAU_mGenEcrasement_I1").expect("LAU_mGenEcrasement_I1");
    let stomp_r = world.actors[stomp]
        .zones
        .as_ref()
        .unwrap()
        .set
        .zones[r3_data::level::collision::ZoneKind::Zde as usize]
        .iter()
        .flatten()
        .filter_map(|s| match *s {
            r3_sim::zones::Shape::Sphere { radius, .. } => Some(radius),
            _ => None,
        })
        .fold(0.0f32, f32::max);
    assert!(stomp_r >= 2.6, "Stomper foot crush ZDE radius should be enlarged (>= 2.6, got {stomp_r})");

    let boss = world.find("LAU_mMastercagSnipe_I1").expect("LAU_mMastercagSnipe_I1");
    assert!(!world.actors[boss].reinit_on_kill, "LAU_mMastercagSnipe_I1 must have reinit_on_kill = false");
    let snipers: Vec<usize> = (1..=6)
        .map(|i| world.find(&format!("LAU_CagouSnipeCRS_0{i}")).expect("sniper"))
        .collect();
    for &s in &snipers {
        assert!(world.actors[s].reinit_on_kill, "Wood_50 sniper {} must have reinit_on_kill = true", world.actors[s].name);
    }

    let mgr = world
        .actors
        .iter()
        .position(|a| a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("LAU_mGestionSnipers_Wood50")))
        .expect("LAU_mGestionSnipers_Wood50");
    // Step 30 ticks so `GestionSnipers.rule[0]` initializes `?_7`/`?_8`/`?_9`/`?_10`
    // and sleeps in `rule[1]`, then trigger Wave 1 exactly as `LAU_mMastercagSnipe`
    // does (clear `NO_AI` bit 17 and set bit 33).
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    world.actors[mgr].custom_bits &= !(1u64 << 16);
    world.actors[mgr].custom_bits |= 1u64 << 32;
    world.actors[boss].custom_bits |= 1u64 << 32;
    for _ in 0..420 {
        world.step(1.0 / 60.0);
    }
    let cur_rule_idx = |w: &World, a: usize| {
        w.actors[a]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .map(|b| b.index)
    };
    assert_eq!(cur_rule_idx(&world, mgr), Some(2), "Wave manager must enter rule[2] (Wave 1 active)");

    // Repeatedly stomp active arena snipers (`KillPerso(Me)` -> reinit back to start
    // pos with `active = true`) until Wave 1 finishes and `?_36` (wave counter)
    // advances from 0 to >= 1 (Wave 2)!
    // Find the lethal death state of `LAU_CagouSnipeCRS` (`state[44]`, state custom bit `0x1`,
    // which `rule[12]` checks before calling `KillPerso(Me)`).
    let sniper_ch = chars
        .characters
        .iter()
        .find(|c| c.node == world.actors[snipers[0]].node)
        .expect("sniper character");
    let lethal_state = sniper_ch
        .states
        .iter()
        .find(|(_, st)| st.index == 44)
        .map(|(&ptr, _)| ptr)
        .expect("CagouSnipeCRS state 44");

    let ray = world.main_actor.unwrap();
    let mut wave_num = 0;
    for _round in 0..20 {
        let rpos = world.actors[ray].position();
        for &s in &snipers {
            if world.actors[s].active && (world.actors[s].custom_bits & (1u64 << 16) == 0) {
                // Place the deployed sniper inside the arena near Rayman (within
                // `too_far` and > 2u from its hidden spawn spot), then trigger its
                // lethal death rule[12] (`KillPerso(Me)` -> `reinit_on_kill`).
                world.actors[s].set_position(rpos + glam::Vec3::new(5.0, 0.0, 0.0));
                world.step(1.0 / 60.0);
                if let Some(m) = world.actors[s].mind.as_mut() {
                    if let Some(v) = m.vars.get_mut(7) {
                        *v = r3_sim::Value::Ptr(Some(lethal_state));
                    }
                    if let Some(v) = m.vars.get_mut(11) {
                        *v = r3_sim::Value::Int(1);
                    }
                }
                let s_model = world.actors[s].mind.as_ref().unwrap().model;
                let die_rule = ai.models[&s_model].rules[12].at;
                world.change_comport(s, Some(Some(die_rule)), None);
            }
        }
        for _ in 0..180 {
            world.step(1.0 / 60.0);
            wave_num = world.actors[mgr]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(36))
                .map_or(0, |v| v.int());
            if wave_num >= 1 {
                break;
            }
        }
        if wave_num >= 1 {
            break;
        }
    }
    assert!(
        wave_num >= 1,
        "Killing Wave 1 snipers must advance LAU_mGestionSnipers_Wood50 wave counter ?_36 to Wave 2 (wave={wave_num}, rule={:?})",
        cur_rule_idx(&world, mgr)
    );

    // 4. Verify player-controlled Stomper turns smoothly & controllably
    //    (improved "Wendekreis" without twitchy overspinning): a 180° reversal
    //    must NOT snap past 120° in 0.5s, yet completes cleanly within ~2s.
    let boss_model = world.actors[boss].mind.as_ref().unwrap().model;
    let walk_rule = ai.models[&boss_model].rules[23].at;
    world.change_comport(boss, Some(Some(walk_rule)), None);
    let init_dir = world.actors[boss].sighting().truncate().normalize();
    let target_dir = -init_dir; // full 180° reversal
    world.input.stick = [0.0, 1.0];
    world.input.world_stick = target_dir.extend(0.0);
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    let mid_dir = world.actors[boss].sighting().truncate().normalize();
    let mid_deg = init_dir.dot(mid_dir).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(
        (25.0..=110.0).contains(&mid_deg),
        "Player-controlled Stomper 0.5s turn should feel weighty and controllable, got {mid_deg:.1}°"
    );
    for _ in 0..105 {
        world.step(1.0 / 60.0);
    }
    let after_dir = world.actors[boss].sighting().truncate().normalize();
    assert!(
        after_dir.dot(target_dir) > 0.9,
        "Player-controlled Stomper must complete a 180° reversal within ~2.2s (dot={:.2})",
        after_dir.dot(target_dir)
    );
}

#[test]
fn intro_15_barrel_intro_and_globox_hug_cutscenes_fire() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "intro_15").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);

    let murfy = world.find("NIN_m_MurfyIntro15_I1").unwrap();
    let barrel = world.find("BEN_Glob_barrel").unwrap();
    let door = world.find("FRG_SpoAutomaticDoor").unwrap();
    let lcher3 = world.find("NIN_ODA_MultiCineTextLcher_I3").unwrap();
    let ray = world.main_actor.unwrap();

    let murfy_rule = |w: &World| {
        w.actors[murfy]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .map(|b| b.index)
    };

    // Simulate realistic voice playback (~2s per voice request) and skip the opening cine.
    let mut voice_until_ms = 0u32;
    let step_with_voice = |w: &mut World, voice_until: &mut u32| {
        let playing = w.clock.time_ms < *voice_until;
        w.set_sound_playback_status(playing, false);
        w.step(1.0 / 60.0);
        for cmd in w.take_sound_commands() {
            if matches!(cmd, r3_sim::SoundCommand::Play { category: r3_sim::SoundCategory::Voice, .. }) {
                *voice_until = w.clock.time_ms + 2000;
            }
        }
    };

    for tick in 0..5000 {
        if tick > 35 && world.is_cutscene_skippable() {
            for _ in 0..16 {
                world.set_sound_playback_status(false, false);
                world.step(1.0 / 60.0);
                let _ = world.take_sound_commands();
                if !world.is_cutscene_skippable() {
                    break;
                }
            }
            voice_until_ms = 0;
        } else {
            step_with_voice(&mut world, &mut voice_until_ms);
        }
        if tick > 40 && !world.is_cutscene_skippable() && murfy_rule(&world) == Some(2) {
            break;
        }
    }
    assert_eq!(murfy_rule(&world), Some(2), "Murfy must enter guide rule[2] after intro_15 opening");

    // Walk Rayman from spawn across Bridge A (triggers Murfy rule[4] manual open `state10 -> state11`),
    // through the cave to the barrel island, and toward Globox's barrel.
    let path = [
        glam::Vec3::new(-72.0, 27.0, -5.0),
        glam::Vec3::new(-35.0, 10.0, -2.0),
        glam::Vec3::new(18.0, 7.0, 8.0),
        glam::Vec3::new(64.0, 44.0, 3.0),
        glam::Vec3::new(68.0, 83.0, 6.0),
        glam::Vec3::new(50.0, 75.0, 18.0),
        glam::Vec3::new(105.0, 92.0, 20.0),
        glam::Vec3::new(148.0, 57.0, 14.0),
        glam::Vec3::new(179.8, 54.7, 7.3),
        glam::Vec3::new(188.4, 52.6, 2.0),
        glam::Vec3::new(197.0, 27.4, -4.6),
        glam::Vec3::new(207.6, 18.7, -5.0),
    ];
    let mut saw_bridge_manual = false;
    let mut exited_bridge_manual = false;
    let mut saw_barrel_cutscene = false;
    let mut saw_barrel_flee = false;
    for target in path {
        let z0 = world
            .collision
            .ray(target + glam::Vec3::Z * 5.0, target - glam::Vec3::Z * 10.0, true)
            .map_or(target.z, |h| h.point.z + 0.05);
        world.actors[ray].set_position(glam::Vec3::new(target.x, target.y, z0));
        for _ in 0..220 {
            step_with_voice(&mut world, &mut voice_until_ms);
            let mr = murfy_rule(&world);
            if mr == Some(4) {
                saw_bridge_manual = true;
            } else if saw_bridge_manual && mr == Some(2) {
                exited_bridge_manual = true;
            }
            if mr == Some(8) && world.is_camera_scripted() {
                saw_barrel_cutscene = true;
            }
            if mr == Some(7) {
                let br = world.actors[barrel]
                    .mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| ai.behavior_ref(r))
                    .map(|b| b.index);
                if matches!(br, Some(2 | 3)) {
                    saw_barrel_flee = true;
                }
            }
        }
    }
    assert!(saw_bridge_manual, "Murfy should trigger Bridge A manual rule[4]");
    assert!(exited_bridge_manual, "IsInAction(Murfy.state10) must stay true across state10->state11 so Murfy exits rule[4]");
    assert!(saw_barrel_cutscene, "Cutscene 1 (Murfy rule[8] scripted barrel intro camera) must fire");
    assert!(saw_barrel_flee, "Murfy must enter rule[7] and BEN_Glob_barrel must flee when approached");

    // Trap the barrel behind FRG_SpoAutomaticDoor (door bit 33, barrel rule[4]), then break it (barrel bit 33).
    world.actors[door].custom_bits |= 1u64 << 32;
    let barrel_model = world.actors[barrel].mind.as_ref().unwrap().model;
    let barrel_r4 = ai.models[&barrel_model].rules[4].at;
    world.actors[barrel].mind.as_mut().unwrap().rule = Some(barrel_r4);
    world.actors[barrel].set_position(glam::Vec3::new(260.6, 58.6, -2.1));
    world.actors[ray].set_position(glam::Vec3::new(260.6, 55.0, -2.1));
    for _ in 0..60 {
        step_with_voice(&mut world, &mut voice_until_ms);
    }
    world.actors[barrel].custom_bits |= 1u64 << 32;
    let mut saw_globox_hug = false;
    for _ in 0..60 {
        step_with_voice(&mut world, &mut voice_until_ms);
        if world.cine.is_playing("cine_intro15_02") {
            saw_globox_hug = true;
            break;
        }
    }
    assert!(
        saw_globox_hug,
        "Breaking the trapped barrel must launch cine_intro15_02 (Globox hug); murfy_rule={:?}, lcher3_bits={:#x}",
        murfy_rule(&world),
        world.actors[lcher3].custom_bits
    );
}

#[test]
fn menu_00_dj_locks_onto_beat_markers_not_450ms() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "menu_00").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);
    let ray = world.find("Rayman").expect("Rayman");
    let dj = world.find("Mic_TheDJ").expect("Mic_TheDJ");
    // Mirror the live audio engine (`external_driver = true`, music playing)
    // so beat-marker generation is tested on the exact production path.
    for _ in 0..10 {
        world.set_sound_playback_status(false, true);
        world.step(1.0 / 60.0);
    }
    // Cross `Mic_TheDJ` into the portal hall (`DistanceYToPerso < 0`) so
    // `Mic_mDJ.rule[2]` calls `SND_SendMusicRequestWithMarkers(0x65000f)` and
    // initializes `Float_3 = 450`.
    let dj_pos = world.actors[dj].position();
    world.actors[ray].set_position(glam::Vec3::new(dj_pos.x, dj_pos.y - 10.0, dj_pos.z));
    for _ in 0..400 {
        world.set_sound_playback_status(false, true);
        world.step(1.0 / 60.0);
    }
    let float_3 = world.actors[dj].mind.as_ref().unwrap().vars[3].float();
    assert!(
        (4200.0..=5100.0).contains(&float_3),
        "menu_00 Mic_TheDJ Float_3 must lock to ~4640ms via music beat markers (not stay stuck at 450ms), got {float_3}"
    );
}

#[test]
fn sk8_levels_spawn_and_surf_on_rail_without_void_teleport() {
    let Some(dir) = data() else { return };
    for name in ["sk8_00", "sk8_10", "sk8_20"] {
        let level = Level::load(&dir, name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let characters = Characters::read(&level).unwrap();
        let mut world = World::new(&level, ai, &characters);
        let surfer = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
        let start = world.actors[surfer].position();
        assert!(start.length() > 100.0, "{name}: surfer spawn expected far from origin, got {start:?}");
        for _ in 0..150 {
            world.step(1.0 / 60.0);
            let p = world.actors[surfer].position();
            assert!(
                p.length() > 100.0,
                "{name}: BEN_TonyHawk teleported near origin/void ({p:?})!"
            );
        }
        let end = world.actors[surfer].position();
        assert_eq!(world.main_actor, Some(surfer), "{name}: main_actor should be BEN_TonyHawk");
        assert!(
            !world.is_cutscene_skippable(),
            "{name}: playable Teensie Highway vehicle must not be flagged as a skippable cutscene"
        );
        let horiz = glam::Vec2::new(end.x - start.x, end.y - start.y).length();
        assert!(
            horiz > 40.0 && (end.z - start.z).abs() < 12.0,
            "{name}: BEN_TonyHawk should surf smoothly along rail (start={start:?}, end={end:?}, horiz={horiz:.1})"
        );
    }
}

#[test]
fn sk8_scroll_speed_stops_sideways_drift_and_mid_rail_auto_jump() {
    let Some(dir) = data() else { return };
    // 1. sk8_00: jump mid-rail, steer right briefly in mid-air, release stick,
    //    and land back on the rail. `GetScrollSpeed(0)` must realign heading
    //    immediately on landing so Rayman rides dead-straight without lingering
    //    sideways drift or a false mid-rail auto-jump.
    let level = Level::load(&dir, "sk8_00").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);
    let surfer = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
    let jump_key = world.controls.key_for("Key_Sauter").expect("Key_Sauter");

    let mut landed_y: Option<f32> = None;
    let mut max_y_drift = 0.0f32;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for tick in 0..360 {
        if tick == 251 {
            world.input.keys.insert(jump_key);
        } else if tick == 258 {
            world.input.keys.remove(&jump_key);
        }
        if tick == 255 {
            world.input.stick = [1.0, 0.0];
        } else if tick == 264 {
            world.input.stick = [0.0, 0.0];
        }
        world.step(1.0 / 60.0);
        // After landing back on the rail (~tick 285, x ≈ 4488), verify zero sideways
        // drift and zero false mid-rail auto-jumps all the way to the real split (x ≈ 4522).
        let p = world.actors[surfer].position();
        if tick >= 288 && p.x >= 4488.0 && p.x <= 4522.0 {
            let y0 = *landed_y.get_or_insert(p.y);
            max_y_drift = max_y_drift.max((p.y - y0).abs());
            min_z = min_z.min(p.z);
            max_z = max_z.max(p.z);
        }
    }
    assert!(landed_y.is_some(), "BEN_TonyHawk should land back on sk8_00 rail after air-steer");
    assert!(
        max_y_drift < 0.05,
        "GetScrollSpeed(0) must eliminate sideways drift after releasing steer (max_y_drift={max_y_drift:.4})"
    );
    assert!(
        max_z - min_z < 0.25,
        "BEN_TonyHawk must not falsely auto-jump mid-rail (z range {min_z:.2}..{max_z:.2})"
    );

    // 2. sk8_10 & sk8_20: verify scrolling rail velocity is non-zero along forward +X.
    for name in ["sk8_10", "sk8_20"] {
        let lvl = Level::load(&dir, name).unwrap();
        let ai = Arc::new(Ai::read(&lvl).unwrap());
        let chars = Characters::read(&lvl).unwrap();
        let mut w = World::new(&lvl, ai, &chars);
        let s = w.find("BEN_TonyHawk").expect("BEN_TonyHawk");
        for _ in 0..90 {
            w.step(1.0 / 60.0);
        }
        let g = w.actors[s].motion.report.ground.expect("surfer on rail");
        let spo = g.spo.expect("rail surface must carry spo");
        let scroll = w.collision.scroll_at(spo, g.mover, g.point);
        assert!(
            scroll.x > 1.0,
            "{name}: rail GetScrollSpeed should point forward along +X (got {scroll:?})"
        );
    }
}

#[test]
fn sk8_00_hidden_planks_unhide_and_register_perso_landing() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "sk8_00").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai, &characters);
    let surfer = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
    let plank1 = world.find("BEN_hidden_1").expect("BEN_hidden_1");

    // Finish initial setup (sets BEN_TonyHawk as main_actor and clears intro).
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    assert!(!world.actors[plank1].visible(), "BEN_hidden_1 starts hidden while far away");

    // Place BEN_TonyHawk approaching BEN_hidden_1 from slightly behind & above.
    let p1 = world.actors[plank1].position();
    world.actors[surfer].set_position(glam::Vec3::new(p1.x - 10.0, p1.y, p1.z + 2.5));
    world.actors[surfer].face(glam::Vec3::X);
    world.actors[surfer].prev_transform = world.actors[surfer].transform;

    let mut plank_visible = false;
    let mut landed_on_plank = false;
    let mut min_x_after_landing = f32::INFINITY;
    let mut x_at_landing = 0.0f32;
    for _ in 0..90 {
        world.step(1.0 / 60.0);
        if world.actors[plank1].visible() {
            plank_visible = true;
        }
        let sp = world.actors[surfer].position();
        if world.actors[surfer].last_collision_actor == Some(plank1) {
            if !landed_on_plank {
                landed_on_plank = true;
                x_at_landing = sp.x;
            }
            min_x_after_landing = min_x_after_landing.min(sp.x);
        }
    }
    assert!(plank_visible, "BEN_hidden_1 must unhide when BEN_TonyHawk comes within too_far=30");
    assert!(landed_on_plank, "Landing on BEN_hidden_1 ZDR must register actor collision (CollideWithPerso)");
    assert!(
        min_x_after_landing >= x_at_landing - 0.6,
        "GetCollidePoint2(3) must land near contact point instead of teleporting backward to plank origin (landing x={x_at_landing:.2}, min_x={min_x_after_landing:.2})"
    );
    let end_p = world.actors[surfer].position();
    assert!(
        end_p.x > p1.x + 15.0 && end_p.z > p1.z - 4.0,
        "BEN_TonyHawk should ride smoothly across hidden planks without falling through (end={end_p:?}, p1={p1:?})"
    );
}

#[test]
fn sk8_end_of_level_triggers_changemap() {
    let Some(dir) = data() else { return };
    for (name, expected_next) in [("sk8_00", "Wood_11"), ("sk8_10", "Swamp_60"), ("sk8_20", "Knaar_10")] {
        let level = Level::load(&dir, name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let characters = Characters::read(&level).unwrap();
        let mut world = World::new(&level, ai.clone(), &characters);
        let surfer = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
        let end_trig = world.find("BEN_gen_end_1").expect("BEN_gen_end_1");

        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        let ep = world.actors[end_trig].position();
        world.actors[surfer].set_position(glam::Vec3::new(ep.x - 15.0, ep.y, ep.z + 1.5));
        world.actors[surfer].face(glam::Vec3::X);
        world.actors[surfer].prev_transform = world.actors[surfer].transform;

        let mut next_level: Option<String> = None;
        for _ in 0..900 {
            world.step(1.0 / 60.0);
            if let Some(target) = world.game_flow.take_pending_map() {
                next_level = Some(target);
                break;
            }
        }
        assert!(
            next_level.as_deref().is_some_and(|t| t.eq_ignore_ascii_case(expected_next)),
            "{name}: reaching BEN_gen_end_1 must finish the level and trigger ChangeMap({expected_next}), got {next_level:?}"
        );
    }
}

#[test]
fn sk8_upward_slopes_keep_board_grounded() {
    let Some(dir) = data() else { return };
    // Verify `BEN_TonyHawk` stays smoothly grounded on upward-sloped rails across
    // `sk8_00`, `sk8_10`, and `sk8_20` instead of launching upward into the air.
    let level = Level::load(&dir, "sk8_00").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let characters = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &characters);
    let surfer = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
    for _ in 0..160 {
        world.step(1.0 / 60.0);
    }
    let start_hit = world
        .collision
        .ray(glam::Vec3::new(4830.0, 738.4, -350.0), glam::Vec3::new(4830.0, 738.4, -380.0), true)
        .expect("sk8_00 upward ramp at x=4830");
    assert!(start_hit.normal.x < -0.10 && start_hit.normal.z > 0.90, "expected upward ramp normal, got {:?}", start_hit.normal);
    world.actors[surfer].set_position(glam::Vec3::new(start_hit.point.x, start_hit.point.y, start_hit.point.z + 0.05));
    world.actors[surfer].face(glam::Vec3::X);
    world.actors[surfer].prev_transform = world.actors[surfer].transform;

    let mut climbed_frames = 0usize;
    let mut max_gap = 0.0f32;
    let mut max_vz = 0.0f32;
    for _ in 0..60 {
        world.step(1.0 / 60.0);
        let a = &world.actors[surfer];
        let p = a.position();
        let Some(below) = world.collision.ray(p + glam::Vec3::Z * 2.0, p - glam::Vec3::Z * 10.0, true) else {
            // Reached the actual end of the ramp (x ~ 4854) where the jump gap begins.
            break;
        };
        climbed_frames += 1;
        let gap = (p.z - below.point.z).abs();
        max_gap = max_gap.max(gap);
        max_vz = max_vz.max(a.speed.z);
        assert!(
            a.motion.on_ground && gap < 0.25,
            "BEN_TonyHawk must stay grounded climbing upward ramp (x={:.2}, gap={gap:.3}, v={:?}, on={})",
            p.x,
            a.speed,
            a.motion.on_ground
        );
    }
    assert!(climbed_frames >= 40, "expected at least 40 grounded frames climbing x=4830..4853 ramp, got {climbed_frames}");
    assert!(max_vz < 8.0, "upward slope must not compound vertical velocity into a rocket launch (max_vz={max_vz:.2})");
    assert!(max_gap < 0.20, "board must hug upward slope tightly (max_gap={max_gap:.3})");
}

#[test]
fn sk8_music_markers_and_post_fx_activate() {
    let Some(dir) = data() else { return };
    for name in ["sk8_00", "sk8_10", "sk8_20"] {
        let level = Level::load(&dir, name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let characters = Characters::read(&level).unwrap();
        let mut world = World::new(&level, ai, &characters);
        let world_actor = world.find("World").expect("World");
        let mut saw_ring_pulse_bit = false;
        let mut max_pulse = 0.0f32;
        let mut max_fx = 0.0f32;
        for _ in 0..180 {
            world.step(1.0 / 60.0);
            if world.actors[world_actor].custom_bits & (1u64 << 27) != 0 {
                saw_ring_pulse_bit = true;
            }
            let (beat, _) = world.sound.music_reactive_pulse();
            max_pulse = max_pulse.max(beat);
            max_fx = max_fx.max(world.effects.music_fx_strength);
        }
        assert!(
            saw_ring_pulse_bit,
            "{name}: World reflex[1] must receive SND_GetMusicMarker(1) beat markers and set bit 28"
        );
        assert!(
            max_pulse > 0.5,
            "{name}: Teensie Highway music must drive music_reactive_pulse() (got {max_pulse:.2})"
        );
        assert!(
            max_fx > 0.5,
            "{name}: LaunchAGO(5011/5001) must enable music_fx_strength (got {max_fx:.2})"
        );
    }
}

#[test]
fn wood_11_waterfall_camera_up_preserves_downward_banking() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "wood_11").expect("load wood_11");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);
    let cam_id = world.find("StdCamer").expect("StdCamer");
    // Simulate `Mic_mGlobWaterfall.rule[1]`'s downward-looking orientation:
    // `SetFullPersoOrientation(-Vector_10 - 0.1 * Vector_11, Vector_11, 0)` where
    // `Vector_10 = (0, 0, 1)` and `Vector_11 = (0, 1, 0)` (waterfall up-stream).
    let look = glam::Vec3::new(0.0, -0.1, -1.0).normalize();
    let bank = glam::Vec3::new(0.0, 1.0, 0.0);
    let right = look.cross(bank).normalize();
    let up = right.cross(look).normalize();
    world.actors[cam_id].transform = glam::Mat4::from_cols(
        (-right).extend(0.0),
        (-look).extend(0.0),
        up.extend(0.0),
        glam::Vec3::new(0.0, 0.0, 20.0).extend(1.0),
    );
    world.actors[cam_id].custom_bits |= 1u64 << 16; // custom_bits::NO_AI (bit 17)
    let cam_up = world.camera_up();
    // With `cam_up` honoring `StdCamer`'s banking, screen-right (`look x cam_up`)
    // aligns with `+X` (the same sign as `right`), NOT inverted `-X` (which
    // happened when FlyCamera hardcoded `Vec3::Z` as up!).
    let screen_right = look.cross(cam_up).normalize();
    assert!(
        screen_right.dot(right) > 0.99,
        "waterfall downward camera screen_right must match StdCamer banking right (got {screen_right:?} vs {right:?}, cam_up={cam_up:?})"
    );
}

#[test]
fn wood_10_bridge_step_up_walks_onto_wooden_planks() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Wood_10").expect("load Wood_10");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);
    let ray = world.main_actor.expect("Rayman");

    // Step past Wood_10's ~8s entry cutscene so Rayman is in normal player control.
    for _ in 0..560 {
        world.step(1.0 / 60.0);
        if !world.cinemascope && world.clock.time_ms > 1500 {
            break;
        }
    }
    assert!(!world.cinemascope, "Wood_10 intro cutscene must finish before bridge walk");

    // Both raised wooden bridge lips in `Wood_10`:
    // Bridge 1: grass (~-27.46) -> wooden planks (~-27.03, +0.43u step)
    // Bridge 2: grass (~-28.14) -> wooden planks (~-27.58, +0.56u step)
    let cases = [
        ("Bridge 1", glam::Vec3::new(37.4, -153.5, -27.42), glam::Vec3::new(40.8, -153.5, -27.03), -27.15),
        ("Bridge 2", glam::Vec3::new(123.5, -166.3, -28.10), glam::Vec3::new(126.4, -164.4, -27.58), -27.72),
    ];
    for (label, start, target, min_plank_z) in cases {
        let dir_xy = glam::Vec3::new(target.x - start.x, target.y - start.y, 0.0).normalize();
        let right = dir_xy.cross(glam::Vec3::Z).normalize();
        world.actors[ray].transform = glam::Mat4::from_cols(
            (-right).extend(0.0),
            (-dir_xy).extend(0.0),
            glam::Vec3::Z.extend(0.0),
            start.extend(1.0),
        );
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.actors[ray].speed = glam::Vec3::ZERO;
        world.actors[ray].motion.on_ground = true;

        // Walk forward along `dir_xy` WITHOUT jumping (feeding real stick input
        // so Rayman's own YLT_RaymanModel runs his authentic walk physics).
        let mut max_z = start.z;
        let mut max_along = 0.0f32;
        let mut trace = Vec::new();
        for t in 0..75 {
            // Point the camera straight along `dir_xy` and push forward stick.
            let p = world.actors[ray].position();
            world.sync_camera(p - dir_xy * 6.0 + glam::Vec3::Z * 2.5, dir_xy);
            world.input.stick = [0.0, 1.0];
            world.step(1.0 / 60.0);
            let p = world.actors[ray].position();
            max_z = max_z.max(p.z);
            max_along = max_along.max((p - start).dot(dir_xy));
            if t % 10 == 0 {
                let g = world.actors[ray].motion.report.ground.map(|g| (g.point.z, g.spo.is_some()));
                let w = world.actors[ray].motion.report.wall.map(|w| (w.normal, w.spo.is_some()));
                trace.push(format!("t={t}: pos={p:.2} on={} g={g:?} w={w:?}", world.actors[ray].motion.on_ground));
            }
        }
        world.input.stick = [0.0, 0.0];
        assert!(
            max_z >= min_plank_z && max_along >= 2.0,
            "{label}: Rayman must walk smoothly onto wooden planks without jumping (start={start:.2}, end={:.2}, max_z={max_z:.2}, max_along={max_along:.2})\n{}",
            world.actors[ray].position(),
            trace.join("\n")
        );
    }
}

#[test]
fn wood_10_dirigible_boards_and_delivers_elber_via_parented_waypoint() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Wood_10").expect("load Wood_10");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);
    let ray = world.main_actor.expect("Rayman");
    let diri = world.find("BEN_Diricanyon").expect("BEN_Diricanyon");
    let elber = world.find("BEN_Elber").expect("BEN_Elber");
    let deathcheck = world.find("BEN_Gen_deathcheck_elber").expect("BEN_Gen_deathcheck_elber");
    let grappin = world.find("BEN_grappin_elber").expect("BEN_grappin_elber");

    // 1. Verify parented boarding waypoint (`lvl:0x491528`) resolves in `BEN_Diricanyon`'s
    //    live world transform (NOT world origin `(0.74, -1.0, 0.06)`!).
    let board_wp = *world
        .waypoints
        .keys()
        .find(|p| p.offset == 0x491528)
        .expect("boarding waypoint 0x491528");
    let diri_pos0 = world.actors[diri].position();
    let wp_world0 = world.wp_position(board_wp).expect("wp_position");
    assert!(
        wp_world0.distance(diri_pos0) < 3.0,
        "parented boarding waypoint must sit inside BEN_Diricanyon (diri={diri_pos0:.2}, wp={wp_world0:.2})"
    );

    // Step past Wood_10's ~8s entry cutscene first so triggers & actors run normally.
    for _ in 0..560 {
        world.step(1.0 / 60.0);
        if !world.cinemascope && world.clock.time_ms > 1500 {
            break;
        }
    }

    // 2. Trigger the canyon dirigible (`BEN_Gen_ou_diricanyon`, which is `BEN_Diricanyon`'s
    //    `Perso_1` gate driven by `BEN_Gen_inter_diricanyon` / `_2`) and place Rayman
    //    at the canyon edge to watch `BEN_Elber` board `BEN_Diricanyon` and ride across.
    let gate = world.find("BEN_Gen_ou_diricanyon").expect("BEN_Gen_ou_diricanyon");
    world.actors[gate].custom_bits |= 1u64 << 32; // custom bit 33 (1-based)
    let lookout = glam::Vec3::new(35.8, -154.3, -27.4);
    world.actors[ray].set_position(lookout);
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[ray].custom_bits &= !(1u64 << 28);

    let disembark_wp = glam::Vec3::new(76.73, -166.94, -26.46);
    let mut boarded_close = false;
    let mut disembarked_ok = false;
    let mut max_ride_offset = 0.0f32;
    let mut trace_log = Vec::new();
    for tick in 0..1500 {
        // Keep Rayman near the active zone so neither actor falls asleep to `too_far`.
        let follow = if world.actors[diri].position().x > 55.0 {
            glam::Vec3::new(72.0, -162.0, -26.5)
        } else {
            lookout
        };
        world.actors[ray].set_position(follow);
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.actors[ray].speed = glam::Vec3::ZERO;
        world.step(1.0 / 60.0);

        let dp = world.actors[diri].position();
        let ep = world.actors[elber].position();
        let d_de = dp.distance(ep);
        let d_rule = world.describe(diri);
        let e_rule = world.describe(elber);
        if tick % 20 == 0 {
            trace_log.push(format!("t={tick}: diri={dp:.1} ({d_rule}) elber={ep:.1} ({e_rule}) dist={d_de:.1} active={} ebits={:#x}", world.actors[elber].active, world.actors[elber].custom_bits));
        }
        if d_rule.contains("rule[2]") && dp.x > 49.0 && d_de < 4.5 {
            boarded_close = true;
        }
        if boarded_close && d_rule.contains("rule[2]") && dp.x > 49.0 && dp.x < 81.0 {
            max_ride_offset = max_ride_offset.max(d_de);
        }
        if boarded_close && ep.distance(disembark_wp) < 14.0 && dp.x > 84.0 && world.actors[elber].active {
            disembarked_ok = true;
            break;
        }
    }
    assert!(
        boarded_close && disembarked_ok && max_ride_offset < 2.5,
        "BEN_Elber must board BEN_Diricanyon tightly and disembark alive near {disembark_wp:.1} (boarded={boarded_close}, disembarked={disembarked_ok}, max_ride_offset={max_ride_offset:.2})\n{}",
        trace_log.join("\n")
    );

    // 3. Defeating BEN_Elber after disembarkation via a lethal fist collider hit
    //    must trigger `BEN_Gen_deathcheck_elber` to spawn/reveal `BEN_grappin_elber`!
    world.actors[elber].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 250,
        kind: 0,
        reals: [0.0, 50.0, 0.0, 0.0],
        vectors: [glam::Vec3::X; 4],
        actors: [Some(ray), None, None, None],
    });
    let mut grappin_ready = false;
    for _ in 0..420 {
        let ep = world.actors[elber].position();
        world.actors[ray].set_position(ep + glam::Vec3::new(-4.0, 0.0, 0.0));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.actors[ray].speed = glam::Vec3::ZERO;
        world.step(1.0 / 60.0);
        if (world.actors[grappin].spo_flags & r3_sim::Spo::INVISIBLE) == 0 && world.actors[grappin].active {
            grappin_ready = true;
            break;
        }
    }
    assert!(
        grappin_ready,
        "killing BEN_Elber must make BEN_Gen_deathcheck_elber spawn/reveal BEN_grappin_elber (dc={}, elber={}, grappin={} flags={:#x} bits={:#x})",
        world.describe(deathcheck),
        world.describe(elber),
        world.describe(grappin),
        world.actors[grappin].spo_flags,
        world.actors[grappin].custom_bits,
    );
}

#[test]
fn sk8_10_falling_plank_does_not_drag_rayman_down_and_reaches_next_rail() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "sk8_10").expect("load sk8_10");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);

    // Let BEN_TonyHawk finish rule[0] intro and jump naturally (`rule[2] -> rule[1]`)
    // via real jump input so `action_root` switches to `railsurf.state13` (not `state1`).
    let jump_key = world.controls.key_for("Action_Sauter").expect("Action_Sauter");
    for t in 0..160 {
        if t == 145 {
            world.input.keys.insert(jump_key);
        } else if t == 148 {
            world.input.keys.remove(&jump_key);
        }
        world.step(1.0 / 60.0);
    }
    let tony = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
    let fp = world.find("BEN_Mic_mFallingPlank_I22").expect("BEN_Mic_mFallingPlank_I22");
    let fp_pos = world.actors[fp].position();
    assert!(world.describe(tony).contains("rule[1]"), "BEN_TonyHawk should be airborne after jumping");

    // Place airborne BEN_TonyHawk descending onto `BEN_Mic_mFallingPlank_I22` (`x = 509.6..517.6`).
    let land_start = glam::Vec3::new(fp_pos.x - 3.0, fp_pos.y, fp_pos.z + 0.8);
    world.actors[tony].transform = glam::Mat4::from_cols(
        glam::Vec4::new(0.0, 1.0, 0.0, 0.0),
        glam::Vec4::new(-1.0, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
        land_start.extend(1.0),
    );
    world.actors[tony].prev_transform = world.actors[tony].transform;
    world.actors[tony].speed = glam::Vec3::new(28.0, 0.0, -10.0);
    world.actors[tony].motion.on_ground = false;
    world.actors[tony].motion.report = Default::default();

    let mut plank_fell = false;
    let mut min_z_before_jump = f32::INFINITY;
    let mut jumped_x = 0.0f32;
    let mut jumped_z = f32::NEG_INFINITY;
    let mut reached_next_rail = false;
    let mut trace = Vec::new();
    for tick in 0..70 {
        world.step(1.0 / 60.0);
        let tp = world.actors[tony].position();
        let fpp = world.actors[fp].position();
        let desc = world.describe(tony);
        if fpp.z < fp_pos.z - 1.0 {
            plank_fell = true;
        }
        if desc.contains("rule[2]") {
            min_z_before_jump = min_z_before_jump.min(tp.z);
        }
        if plank_fell && jumped_x == 0.0 && desc.contains("rule[1]") {
            jumped_x = tp.x;
            jumped_z = tp.z;
        }
        // Next static rail starts at `x = 529.0, z = -181.49` (y ≈ 726..736).
        if tp.x >= 528.8 && tp.z >= -181.7 {
            reached_next_rail = true;
        }
        if tick % 3 == 0 {
            trace.push(format!("t={tick:2}: tony={tp:.2} v={:.1} ({desc}) | fp={fpp:.2}", world.actors[tony].speed));
        }
    }
    assert!(plank_fell, "falling plank must trigger and drop away after contact");
    assert!(
        min_z_before_jump > fp_pos.z - 0.8,
        "falling plank must not drag Rayman down with STEP_DOWN before auto-jump (min_z={min_z_before_jump:.2} vs plank_z={:.2})\n{}",
        fp_pos.z,
        trace.join("\n")
    );
    assert!(
        reached_next_rail,
        "Rayman must clear the gap off BEN_Mic_mFallingPlank_I22 and reach the next rail at x=529, z=-181.5 (jumped=({jumped_x:.2}, {jumped_z:.2}))\n{}",
        trace.join("\n")
    );
}

#[test]
fn fix_video_table_and_menu_10_doctor_otto_cutscene() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "menu_10").expect("load menu_10");
    assert!(
        level.fix.videos.len() >= 18,
        "fix.lvl must decode the Bink video table (got {} entries: {:?})",
        level.fix.videos.len(),
        level.fix.videos
    );
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);
    assert_eq!(world.resolve_video_filename("video3").to_ascii_lowercase(), "menu10.bik");
    assert_eq!(world.resolve_video_filename("video4").to_ascii_lowercase(), "menu20.bik");
    assert_eq!(world.resolve_video_filename("video5").to_ascii_lowercase(), "menu30.bik");
    assert_eq!(world.resolve_video_filename("video7").to_ascii_lowercase(), "swamp51.bik");
    assert_eq!(world.resolve_video_filename("video10").to_ascii_lowercase(), "outro.bik");

    // Move Globox to clinic door waypoint `0x258714` and Rayman to exit `0x27dda0`
    // so `LevelMenu_10` transitions cleanly into Doctor Otto's video (`menu10.bik`) -> `sk8_10`.
    let wp_glob = *world.waypoints.keys().find(|p| p.offset == 0x258714).expect("globox wp");
    let wp_ray = *world.waypoints.keys().find(|p| p.offset == 0x27dda0).expect("rayman wp");
    let glob_pos = world.wp_position(wp_glob).unwrap();
    let ray_pos = world.wp_position(wp_ray).unwrap();
    let glob = world.find("FRG_Globox").expect("FRG_Globox");
    let ray = world.main_actor.expect("Rayman");
    for _ in 0..220 {
        world.actors[glob].set_position(glob_pos);
        world.actors[ray].set_position(ray_pos);
        world.step(1.0 / 60.0);
        if world.game_flow.pending_map.is_some() {
            break;
        }
    }
    let next = world.game_flow.take_pending_map().expect("menu_10 must request ChangeMap(sk8_10)");
    assert!(next.eq_ignore_ascii_case("sk8_10"), "expected sk8_10, got {next}");
    let vids = world.game_flow.take_videos_for_transition();
    assert_eq!(vids.len(), 1, "menu_10 must queue Doctor Otto video before sk8_10 (got {vids:?})");
    assert_eq!(vids[0].filename.to_ascii_lowercase(), "menu10.bik");
}

#[test]
fn sk8_10_ten_fails_prompts_skip_and_awards_full_score() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "sk8_10").expect("load sk8_10");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let characters = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &characters);
    // Step past BEN_TonyHawk's rule[0] intro wait before simulating wipeouts.
    for _ in 0..140 {
        world.step(1.0 / 60.0);
    }
    let tony = world.find("BEN_TonyHawk").expect("BEN_TonyHawk");
    assert_eq!(world.sk8_full_score(), 8000);
    world.sk8_fails = 0;
    world.sk8_skip_prompt_pending = false;

    // Simulate 9 wipeouts (bit 30 rising then clearing on respawn): must NOT prompt yet.
    for _ in 0..9 {
        world.actors[tony].custom_bits |= 1u64 << 29;
        world.step(1.0 / 60.0);
        world.actors[tony].custom_bits &= !(1u64 << 29);
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.sk8_fails, 9);
    assert!(!world.sk8_skip_prompt_pending);

    // 10th wipeout -> prompt opens once respawn settles.
    world.actors[tony].custom_bits |= 1u64 << 29;
    world.step(1.0 / 60.0);
    assert_eq!(world.sk8_fails, 10);
    assert!(!world.sk8_skip_prompt_pending, "must wait for respawn before showing prompt");
    world.actors[tony].custom_bits &= !(1u64 << 29);
    world.step(1.0 / 60.0);
    assert!(world.sk8_skip_prompt_pending, "10th wipeout must trigger Teensie Highway skip prompt");

    // Clicking "No" clears prompt and gives 10 more attempts (no prompt on 11..19, prompts again on 20).
    world.sk8_skip_prompt_pending = false;
    for i in 11..=20 {
        world.actors[tony].custom_bits |= 1u64 << 29;
        world.step(1.0 / 60.0);
        world.actors[tony].custom_bits &= !(1u64 << 29);
        world.step(1.0 / 60.0);
        assert_eq!(world.sk8_skip_prompt_pending, i == 20, "prompt should fire only at fail 20 (i={i})");
    }

    // Clicking "Yes" awards full score (+8000) and transitions to Swamp_60!
    let prev_total = world.game_flow.save.scores[0];
    let target = world.skip_teensie_highway_with_full_score().expect("skip target");
    assert!(target.eq_ignore_ascii_case("Swamp_60"), "expected Swamp_60, got {target}");
    assert_eq!(world.game_flow.pending_map.as_deref(), Some("Swamp_60"));
    assert!(
        world.game_flow.save.scores[0] >= prev_total + 8000,
        "skipping sk8_10 must add full 8000 score (before={prev_total}, after={})",
        world.game_flow.save.scores[0]
    );
}

#[test]
fn swamp_82_piranha_generator_respects_cap_and_cage_spawns_lockjaw() {
    let Some(dir) = data() else { return };
    let lvl = Level::load(&dir, "swamp_82").expect("load swamp_82");
    let chars = Characters::read(&lvl).expect("read characters");
    let ai = Arc::new(Ai::read(&lvl).expect("read ai"));
    let mut world = World::new(&lvl, ai, &chars);

    let ray = world.find("Rayman").expect("Rayman");
    let cage = world.find("FRG_TeenWoodCage_A").expect("FRG_TeenWoodCage_A");
    let lockjaw = world.find("FRG_Powerz_Grappin_A").expect("FRG_Powerz_Grappin_A");
    let piranha_gen = world.find("OLP_GenPiranhaSolo_1").expect("OLP_GenPiranhaSolo_1");

    // Step 1200 ticks (20s) while Rayman is in the main swamp sector: piranha generator
    // must respect `CountGeneratedObjects(Me) <= 10` instead of exhausting all 40 always_slots.
    for _ in 0..1200 {
        world.step(1.0 / 60.0);
    }
    let alive_piranhas = world
        .actors
        .iter()
        .filter(|a| a.active && a.generated_by == Some(piranha_gen))
        .count();
    assert!(
        alive_piranhas <= 11,
        "OLP_GenPiranhaSolo_1 must respect CountGeneratedObjects(Me) <= 10 cap, got {alive_piranhas}"
    );
    let active_pool = world.actors.iter().filter(|a| a.active && a.slot.is_some()).count();
    assert!(
        active_pool <= 20,
        "always_slots pool must retain plenty of free slots for cage Teensies ({active_pool} active slots used)"
    );

    // Stand right beside the shack cage (on the wooden platform) and break `FRG_TeenWoodCage_A`:
    // it must spawn `ALW_mTeensyWood_I1` with zero missing `GenerateObject` calls and unhide
    // `FRG_Powerz_Grappin_A` (Lockjaw powerup).
    world.actors[ray].set_position(glam::Vec3::new(-98.0, -28.1, 4.5));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[cage].hit_points = 1;
    world.actors[cage].custom_bits &= !(1u64 << 16);
    world.actors[cage].collider = Some(r3_sim::Collider {
        hit: true,
        priority: 250,
        kind: 0,
        reals: [0.0, 255.0, 0.0, 0.0],
        vectors: [glam::Vec3::ZERO; 4],
        actors: [Some(ray), None, None, None],
    });
    let mut spawned_teensie = None;
    let mut lockjaw_visible = false;
    for _ in 0..1200 {
        // Keep Rayman standing near the shack so `NO_ANIM_TOO_FAR` doesn't pause the Teensie.
        world.actors[ray].set_position(glam::Vec3::new(-98.0, -28.1, 4.5));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.step(1.0 / 60.0);
        if spawned_teensie.is_none() {
            spawned_teensie = world.actors.iter().position(|a| a.active && !a.template && a.name.contains("TeensyWood"));
        }
        if world.actors[lockjaw].visible() {
            lockjaw_visible = true;
            break;
        }
    }
    assert!(spawned_teensie.is_some(), "breaking FRG_TeenWoodCage_A must spawn ALW_mTeensyWood_I1");
    assert!(
        lockjaw_visible,
        "freed Teensie from FRG_TeenWoodCage_A must unhide FRG_Powerz_Grappin_A (Lockjaw); teensie={} active={} bits={:#x} pos={:.1?} cage={} lockjaw={} spo_flags={:#x} lbits={:#x}",
        world.describe(spawned_teensie.unwrap()),
        world.actors[spawned_teensie.unwrap()].active,
        world.actors[spawned_teensie.unwrap()].custom_bits,
        world.actors[spawned_teensie.unwrap()].position(),
        world.describe(cage),
        world.describe(lockjaw),
        world.actors[lockjaw].spo_flags,
        world.actors[lockjaw].custom_bits,
    );
    assert!(
        !world.unimplemented.iter().any(|((k, _), _)| *k == "GenerateObject"),
        "swamp_82 must not run out of always_slots for GenerateObject: {:?}",
        world.unimplemented
    );
}

#[test]
fn swamp_81_intro_cutscene_and_boat_passengers() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "swamp_81").expect("load swamp_81");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");

    // 1. Intro cutscene: `FRG_CagouSnipeBase_Mudster` must still be alive and fighting
    //    when `JEJ_ODA_DemonStrator_I1` arrives at the clearing (`t ≈ 3.3..6.5s`),
    //    and then get killed on-camera during the cutscene — BOTH with cheats OFF
    //    and with One-Hit Kill enabled!
    for ohk in [false, true] {
        let mut world = World::new(&level, ai.clone(), &chars);
        world.cheats.one_hit_kill = ohk;
        let mudster = world.find("FRG_CagouSnipeBase_Mudster").expect("Mudster");
        let demo = world.find("JEJ_ODA_DemonStrator_I1").expect("DemonStrator");
        let mut alive_during_cutscene_ticks = 0u32;
        let mut died_on_camera = false;
        for tick in 0..540 {
            world.step(1.0 / 60.0);
            let demo_active = (world.actors[demo].custom_bits & (1u64 << 32)) != 0;
            let mudster_alive = world.actors[mudster].active && world.actors[mudster].hit_points > 0;
            if demo_active && mudster_alive {
                alive_during_cutscene_ticks += 1;
            }
            if demo_active && !mudster_alive && alive_during_cutscene_ticks > 60 {
                died_on_camera = true;
            }
            if tick == 240 {
                assert!(
                    mudster_alive,
                    "ohk={ohk}: Mudster must still be alive at t=4.0s when DemonStrator camera watches the fight (hp={}, active={}, desc={})",
                    world.actors[mudster].hit_points,
                    world.actors[mudster].active,
                    world.describe(mudster)
                );
            }
        }
        assert!(
            alive_during_cutscene_ticks >= 120,
            "ohk={ohk}: Mudster must be alive on-camera for at least 2s during the intro cutscene (got {alive_during_cutscene_ticks} ticks)"
        );
        assert!(died_on_camera, "ohk={ohk}: Muddies must finish off Mudster on-camera during the intro cutscene");
    }

    // 2. Boat enemies (`FRG_Barque_A` / `FRG_SnipeBarque_A` and `FRG_Barque_B` / `FRG_SnipeBarque_B1..B2`):
    //    moving and rotating the boat SPO via `ChangeSPOAnySightingType1` / `SetSPOCoordinatesAndMoveType1`
    //    must carry every passenger in `PersoArray_3` right along with the boat until disembark.
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");
    let barque_a = world.find("FRG_Barque_A").expect("FRG_Barque_A");
    let snipe_a = world.find("FRG_SnipeBarque_A").expect("FRG_SnipeBarque_A");
    let barque_b = world.find("FRG_Barque_B").expect("FRG_Barque_B");
    let snipe_b1 = world.find("FRG_SnipeBarque_B1").expect("FRG_SnipeBarque_B1");
    let snipe_b2 = world.find("FRG_SnipeBarque_B2").expect("FRG_SnipeBarque_B2");

    // Place Rayman on the boat dock (Sector 199) and trigger both barges.
    world.actors[ray].set_position(glam::Vec3::new(-401.1, 139.9, -23.7));
    world.actors[ray].prev_transform = world.actors[ray].transform;
    world.actors[barque_a].custom_bits &= !(1u64 << 16);
    world.actors[barque_b].custom_bits &= !(1u64 << 16);
    world.actors[snipe_a].custom_bits &= !((1u64 << 16) | (1u64 << 15));
    world.actors[snipe_b1].custom_bits &= !((1u64 << 16) | (1u64 << 15));
    world.actors[snipe_b2].custom_bits &= !((1u64 << 16) | (1u64 << 15));
    for barge in [barque_a, barque_b] {
        if let Some(p2) = world.actors[barge].mind.as_ref().and_then(|m| m.vars.get(2)).and_then(|v| v.ptr()) {
            if let Some(trig) = world.actors.iter().position(|a| a.data == p2) {
                world.actors[trig].custom_bits |= 1u64 << 32;
            }
        }
    }
    let start_a = world.actors[barque_a].position();
    let start_b = world.actors[barque_b].position();
    let mut moved_a = false;
    let mut moved_b = false;
    for _ in 0..180 {
        world.actors[ray].set_position(glam::Vec3::new(-401.1, 139.9, -23.7));
        world.actors[ray].prev_transform = world.actors[ray].transform;
        world.step(1.0 / 60.0);
        // While still in `PersoArray_3` (before disembark), each passenger must ride on its boat!
        let check_rider = |barge: usize, rider: usize, label: &str| {
            let still_aboard = world.actors[barge]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(3))
                .is_some_and(|v| match v {
                    r3_sim::Value::Array(items) => items.iter().any(|x| x.ptr() == Some(world.actors[rider].data)),
                    _ => false,
                });
            if still_aboard {
                let d = world.actors[rider].position().distance(world.actors[barge].position());
                assert!(
                    d < 6.0,
                    "{label} must ride on its boat instead of floating at spawn (dist={d:.2}, boat={:.1?}, rider={:.1?})",
                    world.actors[barge].position(),
                    world.actors[rider].position()
                );
            }
        };
        if world.actors[barque_a].position().distance(start_a) > 4.0 {
            moved_a = true;
            check_rider(barque_a, snipe_a, "FRG_SnipeBarque_A");
        }
        if world.actors[barque_b].position().distance(start_b) > 4.0 {
            moved_b = true;
            check_rider(barque_b, snipe_b1, "FRG_SnipeBarque_B1");
            check_rider(barque_b, snipe_b2, "FRG_SnipeBarque_B2");
        }
    }
    assert!(moved_a && moved_b, "both FRG_Barque_A and FRG_Barque_B must sail when triggered (moved_a={moved_a}, moved_b={moved_b})");
}

#[test]
fn moor_30_tribelle_sneak_collection_awards_score_and_despawns() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_30").expect("load moor_30");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut world = World::new(&level, ai, &chars);
    let ray = world.main_actor.expect("Rayman");
    let trib = world.find("XAP_NIK_mTribelle_I2").expect("XAP_NIK_mTribelle_I2");
    let grat = world.find("YAM_GenGratificator_I1").expect("YAM_GenGratificator_I1");

    // Let level intro cutscene finish first.
    for _ in 0..540 {
        world.step(1.0 / 60.0);
    }
    let score_before = world.actors[grat].mind.as_ref().and_then(|m| m.vars.get(36)).map(|v| v.int()).unwrap_or(0);
    let tpos = world.actors[trib].position();
    // Place Rayman standing quietly 2.5u from the Tribelle with orbit camera 5.4u behind Rayman
    // (real PlayCamera distance, where flying 4u past the camera is still < 10u from Rayman!).
    let ray_pos = tpos + glam::Vec3::new(0.0, -2.5, 0.0);
    let cam_pos = ray_pos + glam::Vec3::new(0.0, -5.0, 2.0);
    let cam_fwd = (tpos - cam_pos).normalize();
    world.actors[ray].set_position(ray_pos);
    world.actors[ray].speed = glam::Vec3::ZERO;

    let mut saw_rule3 = false;
    let mut saw_rule4 = false;
    let mut saw_score = false;
    for tick in 0..360 {
        if tick > 0 {
            world.actors[ray].set_position(ray_pos);
            world.actors[ray].prev_transform = world.actors[ray].transform;
            world.actors[ray].speed = glam::Vec3::ZERO;
        }
        world.sync_camera(cam_pos, cam_fwd);
        world.step(1.0 / 60.0);
        let desc = world.describe(trib);
        if desc.contains("rule[3]") {
            saw_rule3 = true;
        }
        if desc.contains("rule[4]") {
            saw_rule4 = true;
        }
        let sc = world.actors[grat].mind.as_ref().and_then(|m| m.vars.get(36)).map(|v| v.int()).unwrap_or(0);
        if sc > score_before {
            saw_score = true;
        }
        if !world.actors[trib].active {
            break;
        }
    }
    assert!(saw_rule3, "sneaking up to Tribelle must enter rule[3] celebration");
    assert!(saw_rule4, "Tribelle must finish state4 and enter rule[4] camera fly-past");
    assert!(saw_score, "collecting Tribelle must award score via YAM_GenGratificator_I1");
    assert!(!world.actors[trib].active, "Tribelle must fly off-screen behind the camera and despawn cleanly");
}

#[test]
fn moor_60_raykart_not_skippable_and_smooth_on_ramps_and_stairs() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_60").expect("load moor_60");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");

    let board_kart = || -> (World, usize) {
        let mut w = World::new(&level, std::sync::Arc::clone(&ai), &chars);
        let k = w.find("XAP_Mic_mRayKart_I1").expect("XAP_Mic_mRayKart_I1");
        let r = w.find("Rayman").expect("Rayman");
        // Let moor_60's opening cutscene finish cleanly (just like real play) so ODA_Director.Int_190 == 0.
        for _ in 0..1800 {
            w.set_sound_playback_status(false, false);
            w.step(1.0 / 60.0);
            if !w.is_cutscene_skippable() && !w.cinemascope {
                break;
            }
        }
        let p0 = w.actors[k].position();
        w.actors[r].set_position(p0);
        w.sync_camera(p0 + glam::Vec3::new(0.0, -5.0, 2.0), glam::Vec3::Y);
        // Fast-forward through any cutscene, then board the kart (clearing tower-gate NO_AI)!
        for _ in 0..900 {
            w.set_sound_playback_status(false, false);
            w.actors[k].custom_bits &= !(1u64 << 16);
            if w.main_actor != Some(k) && !w.is_cutscene_skippable() {
                let p = w.actors[k].position();
                w.actors[r].set_position(p);
                w.actors[r].speed = glam::Vec3::ZERO;
                w.sync_camera(p + glam::Vec3::new(0.0, -5.0, 2.0), glam::Vec3::Y);
            }
            w.step(1.0 / 60.0);
            if w.main_actor == Some(k) && w.describe(k).contains("rule[1]") {
                w.step(1.0 / 60.0);
                w.step(1.0 / 60.0);
                assert!(
                    !w.is_cutscene_skippable(),
                    "Mic_mRayKart driving (rule[1]) must never be flagged as a skippable cutscene (cine={}, state={})",
                    w.cinemascope,
                    w.describe(k)
                );
                assert!(w.is_camera_scripted(), "Mic_mRayKart keeps its scripted chase camera");
                break;
            }
        }
        assert_eq!(w.main_actor, Some(k), "Rayman must board XAP_Mic_mRayKart_I1");
        assert!(w.describe(k).contains("rule[1]"), "XAP_Mic_mRayKart_I1 must reach driving rule[1]");
        (w, k)
    };

    // 1. Driving down the moor_60 tower ramp (27.5, 419.4, 13.9) while boosting must NOT
    //    register false floor-edge wall hits or crash/flip into rule[4].
    {
        let (mut w, k) = board_kart();
        let start = glam::Vec3::new(28.5, 418.8, 10.7);
        let dir_xy = glam::Vec3::new(-0.80, -0.60, 0.0).normalize();
        let floor_z = w
            .collision
            .ray_in_sectors_excluding(Some(k), None, start + glam::Vec3::Z * 2.0, start - glam::Vec3::Z * 4.0, true)
            .map_or(start.z, |h| h.point.z + 0.18);
        let sp = glam::Vec3::new(start.x, start.y, floor_z);
        let y = -dir_xy;
        let x = y.cross(glam::Vec3::Z).normalize();
        let z = x.cross(y).normalize();
        w.actors[k].transform = glam::Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), sp.extend(1.0));
        w.actors[k].speed = glam::Vec3::ZERO;
        if let Some(m) = &mut w.actors[k].mind {
            if let Some(v) = m.vars.get_mut(6) {
                *v = r3_sim::Value::Vector(glam::Vec3::ZERO);
            }
            if let Some(v) = m.vars.get_mut(8) {
                *v = r3_sim::Value::Float(0.0);
            }
        }
        for _ in 0..5 {
            w.step(1.0 / 60.0);
        }
        if let Some(m) = &mut w.actors[k].mind {
            if let Some(v) = m.vars.get_mut(11) {
                *v = r3_sim::Value::Int(10000);
            }
        }
        let mut floor_wall_hits = 0;
        let mut crash_ticks = 0;
        for _ in 0..140 {
            w.input.world_stick = dir_xy;
            w.input.stick = [0.0, 1.0];
            w.step(1.0 / 60.0);
            if let Some(wt) = w.actors[k].motion.report.wall {
                if wt.normal.z >= 0.70 {
                    floor_wall_hits += 1;
                }
            }
            if w.describe(k).contains("rule[4]") {
                crash_ticks += 1;
            }
        }
        let end = w.actors[k].position();
        assert_eq!(floor_wall_hits, 0, "RayKart boosting down ramp must never classify floor/ramp edges as walls");
        assert_eq!(crash_ticks, 0, "RayKart boosting down ramp must not crash into rule[4]");
        assert!(end.z < sp.z - 3.5 && sp.distance(end) > 10.0, "RayKart must descend ramp cleanly ({sp:.2?} -> {end:.2?})");
    }

    // 2. Driving both UP and DOWN the moor_60 curved stairs (41.1, 352.7, -2.5) must
    //    never report walkable stair faces as walls or stall mid-staircase.
    for (label, start, dir_xy, want_dz_sign) in [
        ("up", glam::Vec3::new(41.1, 351.0, -7.2), glam::Vec3::new(-0.14, 0.99, 0.0).normalize(), 1.0f32),
        ("down", glam::Vec3::new(39.3, 365.2, -3.6), glam::Vec3::new(0.14, -0.99, 0.0).normalize(), -1.0f32),
    ] {
        let (mut w, k) = board_kart();
        let floor_z = w
            .collision
            .ray_in_sectors_excluding(Some(k), None, start + glam::Vec3::Z * 0.4, start - glam::Vec3::Z * 4.0, true)
            .map_or(start.z, |h| h.point.z + 0.18);
        let sp = glam::Vec3::new(start.x, start.y, floor_z);
        let y = -dir_xy;
        let x = y.cross(glam::Vec3::Z).normalize();
        let z = x.cross(y).normalize();
        w.actors[k].transform = glam::Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), sp.extend(1.0));
        w.actors[k].speed = glam::Vec3::ZERO;
        if let Some(m) = &mut w.actors[k].mind {
            if let Some(v) = m.vars.get_mut(6) {
                *v = r3_sim::Value::Vector(glam::Vec3::ZERO);
            }
            if let Some(v) = m.vars.get_mut(8) {
                *v = r3_sim::Value::Float(0.0);
            }
        }
        for _ in 0..5 {
            w.step(1.0 / 60.0);
        }
        let mut floor_wall_hits = 0;
        let mut air_ticks = 0;
        for _ in 0..160 {
            w.input.world_stick = dir_xy;
            w.input.stick = [0.0, 1.0];
            w.step(1.0 / 60.0);
            if let Some(wt) = w.actors[k].motion.report.wall {
                if wt.normal.z >= 0.70 {
                    floor_wall_hits += 1;
                }
            }
            if w.actors[k].motion.report.ground.is_none() {
                air_ticks += 1;
            }
        }
        let end = w.actors[k].position();
        let dz = end.z - sp.z;
        assert_eq!(floor_wall_hits, 0, "RayKart driving {label} stairs must never report walkable stair faces as walls");
        assert!(
            dz * want_dz_sign > 3.5 && sp.distance(end) > 12.0,
            "RayKart driving {label} stairs must traverse smoothly without getting stuck ({sp:.2?} -> {end:.2?}, dz={dz:.2}, air={air_ticks})"
        );
        assert!(air_ticks < 20, "RayKart driving {label} stairs should hug the staircase instead of bouncing (air={air_ticks})");
    }
}

#[test]
fn moor_60_thrown_potion_bottles_rotate_in_flight() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "moor_60").expect("load moor_60");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai, &chars);
    let arti = w.find("XAP_CagArtiDonkeyKong").expect("XAP_CagArtiDonkeyKong");
    let ray = w.find("Rayman").expect("Rayman");
    let apos = w.actors[arti].position();
    w.cinemascope = false;
    w.actors[ray].set_position(apos + glam::Vec3::new(-18.0, 0.0, 0.0));
    w.actors[ray].custom_bits &= !((1u64 << 16) | (1u64 << 54));
    w.actors[arti].custom_bits &= !(1u64 << 16);
    w.actors[arti].custom_bits |= 1u64 << 20;

    let cam_pos = apos + glam::Vec3::new(-18.0, -10.0, 4.0);
    let cam_fwd = (apos - cam_pos).normalize();
    let mut spawned: Option<usize> = None;
    let mut first_x: Option<glam::Vec3> = None;
    let mut max_rot_diff = 0.0f32;
    let mut max_frame_diff = 0.0f32;
    let mut first_frame: Option<f32> = None;
    for _ in 0..320 {
        w.set_view_camera(cam_pos, cam_fwd);
        w.step(1.0 / 60.0);
        if spawned.is_none() {
            for (id, a) in w.actors.iter().enumerate() {
                if a.active && !a.template && a.model.as_deref() == Some("LAU_mFioleCag_Sht") {
                    spawned = Some(id);
                    break;
                }
            }
        } else if let Some(id) = spawned {
            let a = &w.actors[id];
            if !a.active {
                break;
            }
            let x = a.transform.x_axis.truncate();
            let fx = *first_x.get_or_insert(x);
            max_rot_diff = max_rot_diff.max(fx.distance(x));
            let ff = *first_frame.get_or_insert(a.frame);
            max_frame_diff = max_frame_diff.max((a.frame - ff).abs());
        }
    }
    assert!(spawned.is_some(), "XAP_CagArtiDonkeyKong must throw ALW_mFioleCag_Sht_I1");
    assert!(
        max_rot_diff > 0.5 || max_frame_diff > 2.0,
        "thrown potion bottle must actively rotate in flight (max_rot_diff={max_rot_diff:.3}, max_frame_diff={max_frame_diff:.2})"
    );
}

#[test]
fn menu_20_shock_rocket_ceiling_switch_and_boost() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "menu_20").expect("load menu_20");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai, &chars);
    for t in 0..300 {
        w.step(1.0 / 60.0);
        if t > 30 && !w.cinemascope && w.cine.active_names().is_empty() {
            break;
        }
    }
    w.end_cine("");
    w.cinemascope = false;
    let ray = w.main_actor.expect("Rayman");
    let sw = w.find("FRG_Switch_Mural_02").expect("FRG_Switch_Mural_02");
    let sw_pos = w.actors[sw].position();

    // Stand directly along the 61° angled ceiling shaft axis (`(156.5, -279.3, -98.9)` -> `sw_pos`),
    // settle into grounded playable `rule[2]`, equip Shock Rocket (`suit = 3`), and verify altitude cap `global.vars[3]`.
    let launch_pos = glam::Vec3::new(151.5, -284.7, -112.0);
    w.actors[ray].set_position(launch_pos);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    for _ in 0..160 {
        w.step(1.0 / 60.0);
        if w.describe(ray).contains("rule[2]") && w.actors[ray].motion.report.ground.is_some() {
            break;
        }
    }
    w.equip_suit(Some(3));
    for _ in 0..10 {
        w.step(1.0 / 60.0);
    }
    let ray_z = w.actors[ray].position().z;
    let global_id = w.find("global").expect("global");
    let alt_cap = w.actors[global_id].mind.as_ref().and_then(|m| m.vars.get(3)).map_or(0.0, |v| v.float());
    assert!(
        alt_cap > ray_z + 20.0,
        "equip_suit(Some(3)) must populate global.vars[3] altitude cap above Rayman (got {alt_cap}, ray_z={ray_z})"
    );

    // Fire Shock Rocket via Shoot (`Key_Tirer` + mouse 0 + `pad_buttons(15)`) and verify:
    // 1. Holding Shoot while flying in `YAM_Poing.rule[4]` boosts flight speed (~1.85×).
    // 2. Steering up the ceiling shaft reliably triggers `FRG_Switch_Mural_02` (bit 33 = 1).
    let aim_xy = glam::Vec3::new(sw_pos.x - launch_pos.x, sw_pos.y - launch_pos.y, 0.0).normalize();
    w.actors[ray].transform = {
        let mut m = w.actors[ray].transform;
        let x = aim_xy.cross(glam::Vec3::Z).normalize();
        m.x_axis = x.extend(0.0);
        m.y_axis = (-aim_xy).extend(0.0);
        m.z_axis = glam::Vec3::Z.extend(0.0);
        m
    };

    let shoot_key = w.controls.key_for("Key_Tirer").expect("Key_Tirer");
    let mut rocket_id: Option<usize> = None;
    let mut aim_ticks = 0u32;
    let mut base_speed = 0.0f32;
    let mut boosted_speed = 0.0f32;
    let mut flight_ticks = 0u32;
    let mut saw_rocket_shockwave = false;
    let mut saw_rocket_fire = false;
    let mut saw_rocket_smoke = false;

    for t in 0..420 {
        let in_rule6_now = rocket_id.is_some_and(|p| w.describe(p).contains("rule[6]"));
        let in_rule4_now = rocket_id.is_some_and(|p| w.describe(p).contains("rule[4]"));
        if !in_rule6_now && !in_rule4_now {
            // 1st Shoot press enters Shock Rocket aiming mode (`YAM_Poing.rule[6]`)
            let press = (2..8).contains(&t);
            if press {
                w.input.keys.insert(shoot_key);
                w.input.mouse_buttons.insert(0);
                w.input.pad_buttons.insert(15);
            } else {
                w.input.keys.remove(&shoot_key);
                w.input.mouse_buttons.remove(&0);
                w.input.pad_buttons.remove(&15);
            }
        } else if in_rule6_now {
            // Aim directly up the angled ceiling shaft toward `sw_pos`, then 2nd Shoot press fires into flight (`rule[4]`)!
            aim_ticks += 1;
            if let Some(poing) = rocket_id {
                let dir = (sw_pos - w.actors[poing].position()).normalize_or(glam::Vec3::Z);
                w.actors[poing].transform = {
                    let pos = w.actors[poing].position();
                    let up_ref = if dir.z.abs() > 0.95 { glam::Vec3::Y } else { glam::Vec3::Z };
                    let x = dir.cross(up_ref).normalize();
                    let z = x.cross(dir).normalize();
                    glam::Mat4::from_cols(x.extend(0.0), (-dir).extend(0.0), z.extend(0.0), pos.extend(1.0))
                };
            }
            let fire = (8..13).contains(&aim_ticks);
            if fire {
                w.input.keys.insert(shoot_key);
                w.input.mouse_buttons.insert(0);
                w.input.pad_buttons.insert(15);
            } else {
                w.input.keys.remove(&shoot_key);
                w.input.mouse_buttons.remove(&0);
                w.input.pad_buttons.remove(&15);
            }
        } else if rocket_id.is_some() {
            flight_ticks += 1;
            // Release for first 5 ticks in rule[4] to measure baseline speed (~15 u/s) and arm boost,
            // then hold Shoot to verify boosted flight (~27.75 u/s)!
            let boost = flight_ticks >= 6;
            if boost {
                w.input.keys.insert(shoot_key);
                w.input.mouse_buttons.insert(0);
                w.input.pad_buttons.insert(15);
            } else {
                w.input.keys.remove(&shoot_key);
                w.input.mouse_buttons.remove(&0);
                w.input.pad_buttons.remove(&15);
            }
            // Keep stick neutral so the rocket flies straight along the aimed 61° shaft axis into `FRG_Switch_Mural_02`
            w.input.stick = [0.0, 0.0];
        }
        w.step(1.0 / 60.0);
        if rocket_id.is_none() {
            rocket_id = w.shock_rocket_actor();
        }
        if let Some(poing) = rocket_id {
            if w.describe(poing).contains("rule[4]") {
                let spd = w.actors[poing].speed.length();
                if flight_ticks == 4 {
                    base_speed = spd;
                } else if flight_ticks >= 8 {
                    boosted_speed = boosted_speed.max(spd);
                }
            }
        }
        if w.effects.shockwaves.iter().any(|s| s.is_bomb && s.end_radius >= 4.0 && s.light_intensity >= 3.5) {
            saw_rocket_shockwave = true;
        }
        if w.effects.volumetric_fx.iter().any(|v| v.kind == r3_sim::VolumetricFxKind::BlastFireball) {
            saw_rocket_fire = true;
        }
        if w.effects.volumetric_fx.iter().any(|v| v.kind == r3_sim::VolumetricFxKind::BlastSmoke) {
            saw_rocket_smoke = true;
        }
        if w.actors[sw].custom_bits & (1u64 << 32) != 0 {
            for _ in 0..4 {
                w.step(1.0 / 60.0);
                if w.effects.shockwaves.iter().any(|s| s.is_bomb && s.end_radius >= 4.0 && s.light_intensity >= 3.5) {
                    saw_rocket_shockwave = true;
                }
                if w.effects.volumetric_fx.iter().any(|v| v.kind == r3_sim::VolumetricFxKind::BlastFireball) {
                    saw_rocket_fire = true;
                }
                if w.effects.volumetric_fx.iter().any(|v| v.kind == r3_sim::VolumetricFxKind::BlastSmoke) {
                    saw_rocket_smoke = true;
                }
            }
            break;
        }
    }
    assert!(rocket_id.is_some(), "Shock Rocket must launch and enter flight rule[4] (ray={})", w.describe(ray));
    assert!(
        base_speed > 10.0 && boosted_speed > base_speed * 1.45 && boosted_speed > 22.0,
        "holding Shoot while flying Shock Rocket must boost speed (ticks={flight_ticks}, base={base_speed:.2}, boosted={boosted_speed:.2}, poing={:?})",
        rocket_id.map(|p| (w.describe(p), w.actors[p].position()))
    );
    assert!(
        w.actors[sw].custom_bits & (1u64 << 32) != 0,
        "Shock Rocket flying into the menu_20 ceiling shaft must trigger FRG_Switch_Mural_02 (sw={}, poing={:?}, dist={:?})",
        w.describe(sw),
        rocket_id.map(|p| (w.describe(p), w.actors[p].position())),
        rocket_id.map(|p| w.actors[p].position().distance(sw_pos))
    );
    assert!(saw_rocket_shockwave, "Shock Rocket detonation must emit a refractive ShockwaveBlast with dynamic light");
    assert!(saw_rocket_fire, "Shock Rocket detonation must emit 3D volumetric BlastFireball");
    assert!(saw_rocket_smoke, "Shock Rocket detonation must emit 3D volumetric BlastSmoke");
    assert!(w.effects.beams.is_empty(), "Shock Rocket hit/detonation must not spawn electric lightning beams");
}

#[test]
fn menu_30_staircase_red_gems_stay_awake_and_collectible() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "menu_30").expect("load menu_30");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai, &chars);
    for t in 0..300 {
        w.step(1.0 / 60.0);
        if t > 30 && !w.cinemascope && w.cine.active_names().is_empty() {
            break;
        }
    }
    w.end_cine("");
    w.cinemascope = false;
    let ray = w.main_actor.expect("Rayman");
    let mgr = w.find("FRG_Pickup_Manager_Red").expect("FRG_Pickup_Manager_Red");
    let mgr_pos = w.actors[mgr].position();

    // Stand briefly near `FRG_Pickup_Manager_Red` in sector 51 so it initializes its 11 red gems.
    w.actors[ray].set_position(mgr_pos + glam::Vec3::new(0.0, 0.0, 1.0));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..35 {
        w.step(1.0 / 60.0);
    }
    let list_idx = w.cheap_lists.iter().position(|l| l.owner == mgr).expect("FRG_Pickup_Manager_Red cheap list");
    let initial_active = w.cheap_lists[list_idx].items.iter().filter(|i| i.active).count();
    assert!(initial_active >= 10, "FRG_Pickup_Manager_Red should have active red gems (got {initial_active}, mgr={})", w.describe(mgr));

    // Move Rayman up onto the spiral stairs in sector 105 (outside manager's sector 51)
    // near item 2 `(163.85, -290.11, -137.22)` and verify gems continue rotating and collecting!
    let target_pos = w.cheap_lists[list_idx].items[2].position;
    w.actors[ray].set_position(target_pos + glam::Vec3::new(0.0, 0.0, 2.8));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    let axis0 = w.actors[mgr].transform.x_axis.truncate();
    for _ in 0..20 {
        w.step(1.0 / 60.0);
    }
    let axis1 = w.actors[mgr].transform.x_axis.truncate();
    assert!(
        axis0.distance(axis1) > 0.01,
        "staircase red gems in sector 105 must stay awake and rotate while manager sits in sector 51 (axis {axis0:?} -> {axis1:?})"
    );

    // Touch item 2 directly: must collect cleanly.
    w.actors[ray].set_position(target_pos);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..15 {
        w.step(1.0 / 60.0);
    }
    assert!(
        !w.cheap_lists[list_idx].items[2].active,
        "touching an upper-staircase red gem in menu_30 must collect it"
    );
}

#[test]
fn knaar_30_knaaren_patrol_turns_cleanly_and_stays_upright() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Knaar_30").expect("load Knaar_30");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai, &chars);
    let ray = w.main_actor.expect("Rayman");
    w.cheats.god_mode = true;
    w.cinemascope = false;

    let k2 = w.find("OLP_Knaaren_2").expect("OLP_Knaaren_2");
    // Stand in the corridor sector near `OLP_Knaaren_2` and `OLP_Knaaren_1` + followers
    // and let them patrol & turn at dead-end waypoints for 10 seconds.
    w.actors[ray].set_position(glam::Vec3::new(-193.0, 96.0, 5.5));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    let mut min_k2_y = f32::INFINITY;
    let mut max_k2_y = f32::NEG_INFINITY;
    for _ in 0..600 {
        w.step(1.0 / 60.0);
        let p2 = w.actors[k2].position();
        min_k2_y = min_k2_y.min(p2.y);
        max_k2_y = max_k2_y.max(p2.y);
        for a in &w.actors {
            if a.active && matches!(a.model.as_deref(), Some("EbK_Knaaren_Simple" | "ODA_NewFollower")) {
                let up_z = a.transform.z_axis.truncate().normalize_or(glam::Vec3::Z).z;
                assert!(
                    up_z > 0.90,
                    "Knaaren {} must stay upright without tipping into walls (up_z={up_z:.3}, pos={:.1?})",
                    a.name,
                    a.position()
                );
            }
        }
    }
    assert!(
        min_k2_y > 78.0 && max_k2_y < 126.0,
        "OLP_Knaaren_2 must turn cleanly at dead-end waypoints instead of walking through corridor walls (y in {min_k2_y:.1}..{max_k2_y:.1})"
    );
}

#[test]
fn knaar_45_shaky_floors_respect_egg_and_script_triggers_without_sound_spam() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Knaar_45").expect("load Knaar_45");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai, &chars);
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    w.end_cine("");
    let ray = w.main_actor.expect("Rayman");
    w.cinemascope = false;
    w.cheats.god_mode = true;

    let gross = w.find("GST_SPODalle_GrosseDalle_01").expect("GST_SPODalle_GrosseDalle_01");
    let fall1 = w.find("YBA_Gen_fall_1").expect("YBA_Gen_fall_1");

    // 1. Walking on `GST_SPODalle_GrosseDalle_01` (`UByte_0 = 4`, scripted-only collapse)
    // must NOT shake prematurely or spam rock-grinding Play/Stop audio every tick.
    w.actors[ray].set_position(glam::Vec3::new(-47.3, -218.87, -53.2));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    let _ = w.take_sound_commands();
    let mut gross_plays = 0usize;
    for _ in 0..90 {
        w.input.stick = [0.0, 0.5];
        w.input.world_stick = glam::Vec3::Y;
        w.step(1.0 / 60.0);
        for cmd in w.take_sound_commands() {
            if matches!(cmd, r3_sim::SoundCommand::Play { actor: Some(a), .. } if a == gross) {
                gross_plays += 1;
            }
        }
    }
    assert_eq!(gross_plays, 0, "GST_SPODalle_GrosseDalle_01 must not emit rock-shake audio spam before scripted trigger");
    assert!(w.describe(gross).contains("rule[1]"), "GST_SPODalle_GrosseDalle_01 must stay intact until scripted trigger ({})", w.describe(gross));

    // 2. Walking on `YBA_Gen_fall_1` (`UByte_0 = 2`, egg-triggered slab) WITHOUT an egg
    // must NOT shake or collapse; carrying an egg (`Rayman.UByte_0 == 5`) MUST collapse it reliably.
    let f1_pos = w.actors[fall1].position();
    w.actors[ray].set_position(f1_pos + glam::Vec3::new(0.0, 0.0, 1.2));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..15 {
        w.step(1.0 / 60.0);
    }
    let _ = w.take_sound_commands();
    let mut fall1_no_egg_plays = 0usize;
    for _ in 0..60 {
        w.input.stick = [0.0, 0.0];
        w.step(1.0 / 60.0);
        for cmd in w.take_sound_commands() {
            if matches!(cmd, r3_sim::SoundCommand::Play { actor: Some(a), .. } if a == fall1) {
                fall1_no_egg_plays += 1;
            }
        }
    }
    assert_eq!(fall1_no_egg_plays, 0, "egg-triggered slab YBA_Gen_fall_1 must not shake/spam sound without an egg");
    assert!(w.describe(fall1).contains("rule[1]"), "YBA_Gen_fall_1 must stay intact without an egg ({})", w.describe(fall1));

    // Stand on `YBA_Gen_fall_1`'s actual floor SPO (`SuperObjectArray_1[0]`) and verify
    // carrying an egg (`Rayman.UByte_0 == 5`) collapses it reliably!
    let f1_spo_ptr = w.actors[fall1]
        .mind
        .as_ref()
        .and_then(|m| m.vars.get(1))
        .and_then(|v| match v {
            r3_sim::Value::Array(items) => items.first().and_then(|x| x.ptr()),
            _ => None,
        })
        .expect("YBA_Gen_fall_1 SuperObjectArray_1[0]");
    let f1_spo_pos = w.actors[fall1].position();
    w.actors[ray].set_position(f1_spo_pos + glam::Vec3::new(0.0, 0.0, 1.5));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    for _ in 0..20 {
        w.step(1.0 / 60.0);
    }
    // Hold Rayman's AI briefly with synthetic egg state (`UByte_0 = 5`) and ground contact
    // on `YBA_Gen_fall_1`'s SPO (`f1_spo_ptr`), verifying `NIN_m_SPODalle.rule[1]` enters `rule[2]`!
    w.actors[ray].custom_bits |= 1u64 << 16;
    if let Some(m) = w.actors[ray].mind.as_mut() {
        m.vars[0] = r3_sim::Value::Int(5);
    }
    if let Some(g) = w.actors[ray].motion.report.ground.as_mut() {
        g.spo = Some(f1_spo_ptr);
        g.mover = w.spos.iter().position(|s| s.at == f1_spo_ptr);
    }
    let mut fell_with_egg = false;
    for _ in 0..150 {
        if let Some(g) = w.actors[ray].motion.report.ground.as_mut() {
            g.spo = Some(f1_spo_ptr);
            g.mover = w.spos.iter().position(|s| s.at == f1_spo_ptr);
        }
        w.step(1.0 / 60.0);
        if !w.describe(fall1).contains("rule[1]") {
            fell_with_egg = true;
            break;
        }
    }
    w.actors[ray].custom_bits &= !(1u64 << 16);
    assert!(
        fell_with_egg,
        "YBA_Gen_fall_1 must shake and collapse reliably when carrying an egg (ray_gnd={:?}, fall1={})",
        w.actors[ray].motion.report.ground.as_ref().and_then(|g| g.spo),
        w.describe(fall1)
    );

    // 3. Scripted trigger (`Perso_2` sets bit 33) on `GST_SPODalle_GrosseDalle_01` must collapse it reliably.
    let trig_ptr = w.actors[gross].mind.as_ref().and_then(|m| m.vars.get(2)).and_then(|v| v.ptr()).expect("Perso_2 trigger");
    let trig = w.actors.iter().position(|a| a.data == trig_ptr).expect("trigger actor");
    w.actors[ray].set_position(glam::Vec3::new(-47.3, -218.87, -53.2));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[trig].custom_bits |= 1u64 << 32;
    let mut gross_collapsed = false;
    for _ in 0..150 {
        w.step(1.0 / 60.0);
        if !w.describe(gross).contains("rule[1]") {
            gross_collapsed = true;
            break;
        }
    }
    assert!(
        gross_collapsed,
        "GST_SPODalle_GrosseDalle_01 must collapse reliably once its scripted trigger sets bit 33 ({})",
        w.describe(gross)
    );
}

#[test]
fn mount_50_snowmen_break_on_charged_fist_and_oob_bonus_and_can_are_hidden() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "mount_50").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();

    // 1. Unreferenced stray OOB red can `PSY_YAM_mPowerz_I8` must be deactivated and hidden.
    let oob_can = w.find("PSY_YAM_mPowerz_I8").expect("PSY_YAM_mPowerz_I8");
    assert!(!w.actors[oob_can].active, "OOB stray PSY_YAM_mPowerz_I8 must be inactive");
    assert!(!w.actors[oob_can].visible(), "OOB stray PSY_YAM_mPowerz_I8 must be hidden");

    // 2. `PSY_Mic_mGenBonus_checkpoint` must NOT emit a floating yellow `$` icon (`4012`)
    //    above the unspawned hidden `PSY_YAM_M_CagouSnipeBase_checkpoint` at `[87.7, 254.1, 175.0]`.
    let checkpoint_enemy = w.find("PSY_YAM_M_CagouSnipeBase_checkpoint").expect("checkpoint sniper");
    let enemy_pos = w.actors[checkpoint_enemy].position();
    // Wait until level-entry arrival finishes (`rule[0|1|2]`)!
    for _ in 0..360 {
        w.step(1.0 / 60.0);
        if w.clock.frame > 40
            && w.cine.active_names().is_empty()
            && w.actors[ray]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| ai.behavior_ref(r))
                .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
        {
            break;
        }
    }
    assert!(!w.actors[checkpoint_enemy].visible(), "checkpoint sniper starts hidden");
    assert!(
        w.effects.sprites().iter().all(|s| s.position.distance(enemy_pos) > 5.0),
        "Mic_mGenBonus must suppress floating $ icon while Perso_0 is hidden"
    );

    // 3. `mount_50` breakable snowmen (`PSY_NIK_mSpoBreakable_I1 -> I2 -> bonhomme02`):
    //    stand right on the snow terrace in front of `I1` (near `(-4.5, 43.0)` looking at the snowmen)
    //    and verify a charged punch breaks `I1` and activates stage 2 (`I2`).
    let sn1 = w.find("PSY_NIK_mSpoBreakable_I1").expect("PSY_NIK_mSpoBreakable_I1");
    let sn2 = w.find("PSY_NIK_mSpoBreakable_I2").expect("PSY_NIK_mSpoBreakable_I2");
    let sn1_pos = w.actors[sn1].position();
    let hit = [
        glam::Vec3::new(-4.5, 43.0, 91.0),
        glam::Vec3::new(sn1_pos.x + 4.0, sn1_pos.y - 4.0, sn1_pos.z + 4.0),
    ]
    .into_iter()
    .find_map(|p| w.collision.ray(p, p - glam::Vec3::Z * 15.0, true))
    .expect("terrace ground in front of snowman");
    w.actors[ray].set_position(hit.point + glam::Vec3::Z * 0.05);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    let to_sn1 = glam::Vec3::new(sn1_pos.x - hit.point.x, sn1_pos.y - hit.point.y, 0.0).normalize();
    w.actors[ray].face(to_sn1);
    for _ in 0..20 {
        w.actors[ray].face(to_sn1);
        w.sync_camera(hit.point - to_sn1 * 5.0 + glam::Vec3::Z * 2.0, to_sn1);
        w.step(1.0 / 60.0);
    }
    assert!(w.actors[sn1].active && w.actors[sn1].visible(), "snowman I1 starts active & visible");
    assert!(!w.actors[sn2].active, "snowman stage 2 (I2) starts inactive");

    let shoot_key = w.controls.key_for("Key_Tirer").or_else(|| w.controls.key_for("Action_Tirer")).unwrap();
    let strafe_key = w.controls.key_for("Key_Strafe").expect("Key_Strafe");
    let ray_pos = w.actors[ray].position();
    let mut min_fist_dist = f32::INFINITY;
    let mut closest_fist_pos = glam::Vec3::ZERO;
    let mut saw_lock = None;
    let mut fist_trace = Vec::new();
    // Hold strafe + charge fist for 140 ticks (full charge), then release to throw!
    for f in 0..240 {
        w.input.keys.clear();
        w.input.pad_buttons.clear();
        w.input.keys.insert(strafe_key);
        if f < 140 {
            w.input.keys.insert(shoot_key);
        }
        w.sync_camera(ray_pos - to_sn1 * 5.0 + glam::Vec3::Z * 2.0, to_sn1);
        w.step(1.0 / 60.0);
        if let Some(p147) = w.actors[ray].mind.as_ref().and_then(|m| m.vars.get(147)).and_then(|v| v.ptr()) {
            if let Some(t) = w.actors.iter().find(|a| a.data == p147) {
                saw_lock = Some(t.name.clone());
            }
        }
        for (i, a) in w.actors.iter().enumerate() {
            if a.active && !a.template && a.name.contains("Poing") {
                let fp = a.position();
                let d = fp.distance(sn1_pos);
                if d < min_fist_dist {
                    min_fist_dist = d;
                    closest_fist_pos = fp;
                }
                if (139..=156).contains(&f) && fist_trace.len() < 12 {
                    fist_trace.push((f, fp, w.describe(i)));
                }
            }
        }
        if w.actors[sn2].active {
            break;
        }
    }
    let sn1_bits = w.actors[sn1].custom_bits;
    let ray_sight = w.actors[ray].sighting();
    let cam_sight = w.find("StdCamer").map(|c| (w.actors[c].position(), w.actors[c].sighting(), w.is_camera_scripted()));
    let sn1_zde = w.actors[sn1].zones.as_ref().map(|z| z.active_mask(r3_data::level::collision::ZoneKind::Zde));
    assert!(
        w.actors[sn2].active,
        "charged punch must break PSY_NIK_mSpoBreakable_I1 and reveal I2 (ray={:.2?}, sight={ray_sight:.2?}, cam={cam_sight:?}, to_sn1={to_sn1:.2?}, sn1={:.2?}, sn1_bits={sn1_bits:#x}, sn1_zde={sn1_zde:?}, sn1_desc={}, lock={saw_lock:?}, min_fist_dist={min_fist_dist:.2} @ {closest_fist_pos:.2?}, trace={fist_trace:?})",
        w.actors[ray].position(),
        sn1_pos,
        w.describe(sn1),
    );
}

#[test]
fn mount_4x_snowboard_crash_recovers_without_loop_and_blocks_first_person() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "mount_4x").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();
    let board = w
        .actors
        .iter()
        .position(|a| a.model.as_deref() == Some("Mic_mSnowSurf"))
        .expect("mount_4x Mic_mSnowSurf snowboard actor");

    // Step past initial setup, move Rayman onto the snowboard (`DistanceToPerso < 8`),
    // and let `Mic_mSnowSurf` mount (`rule[4]`) and drop into downhill riding (`rule[5]`).
    for _ in 0..40 {
        w.step(1.0 / 60.0);
    }
    let bpos = w.actors[board].position();
    w.actors[ray].set_position(bpos);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..480 {
        w.step(1.0 / 60.0);
        if w.describe(board).contains("rule[5]") {
            break;
        }
    }
    assert!(
        w.describe(board).contains("rule[5]"),
        "board should reach riding rule[5], got {} (ray={})",
        w.describe(board),
        w.describe(ray)
    );
    assert!(!w.can_first_person_look(), "first-person look must be blocked while riding the mount_4x snowboard");

    // Find a downhill-facing `0x0040` barrier wall (`n.y > 0.3`, blocking `-Y` descent)
    // that has rideable snow ground directly uphill of it.
    let col = r3_data::level::collision::Collision::read(&level).unwrap();
    let mut launch_spot = None;
    'outer: for inst in &col.instances {
        let Some(mesh) = col.meshes.get(&inst.mesh) else { continue };
        let m = glam::Mat4::from_cols_array_2d(&inst.transform);
        for g in &mesh.triangles {
            let flags = g.material.and_then(|p| col.materials.get(&p)).and_then(|mt| mt.collide).map_or(0, |c| c.flags);
            if flags & 0x0040 == 0 {
                continue;
            }
            for (ti, t) in g.triangles.iter().enumerate() {
                let a = m.transform_point3(glam::Vec3::from(mesh.vertices[t[0] as usize]));
                let b = m.transform_point3(glam::Vec3::from(mesh.vertices[t[1] as usize]));
                let c = m.transform_point3(glam::Vec3::from(mesh.vertices[t[2] as usize]));
                let n = g
                    .normals
                    .get(ti)
                    .map(|v| m.transform_vector3(glam::Vec3::from(*v)).normalize_or_zero())
                    .unwrap_or_else(|| (b - a).cross(c - a).normalize_or_zero());
                if n.z.abs() < 0.3 && n.y > 0.25 {
                    let mid = (a + b + c) / 3.0;
                    let n2 = glam::Vec3::new(n.x, n.y, 0.0).normalize();
                    let probe = mid + n2 * 5.0 + glam::Vec3::Z * 5.0;
                    if let Some(ghit) = w.collision.ray(probe, probe - glam::Vec3::Z * 20.0, true) {
                        if (ghit.point.z - mid.z).abs() < 4.0 {
                            launch_spot = Some((ghit.point, n2));
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    let (ground_pt, barrier_normal) = launch_spot.expect("mount_4x must have a rideable approach to a 0x0040 barrier wall");
    w.actors[board].set_position(ground_pt + glam::Vec3::Z * 0.2);
    w.actors[board].prev_transform = w.actors[board].transform;
    w.actors[board].speed = -barrier_normal * 28.0;
    w.actors[board].face(-barrier_normal);

    let mut rule3_entries = 0usize;
    let mut was_in_rule3 = false;
    let mut recovered_to_rule5 = false;
    let mut ticks_since_rule3_exit = 999usize;
    let mut min_gap_between_rule3 = usize::MAX;
    let mut max_z_above = 0.0f32;
    let base_z = ground_pt.z;
    for _ in 0..240 {
        w.step(1.0 / 60.0);
        let desc = w.describe(board);
        let in_r3 = desc.contains("rule[3]");
        if in_r3 && !was_in_rule3 {
            rule3_entries += 1;
            if rule3_entries > 1 {
                min_gap_between_rule3 = min_gap_between_rule3.min(ticks_since_rule3_exit);
            }
        }
        if was_in_rule3 && !in_r3 {
            ticks_since_rule3_exit = 0;
            if desc.contains("rule[5]") {
                recovered_to_rule5 = true;
            }
        } else if !in_r3 {
            ticks_since_rule3_exit += 1;
        }
        was_in_rule3 = in_r3;
        max_z_above = max_z_above.max(w.actors[board].position().z - base_z);
    }
    assert!(
        rule3_entries >= 1 && rule3_entries <= 4 && min_gap_between_rule3 >= 10,
        "snowboard barrier impact must recover cleanly without re-entering rule[3] on a stale wall (entries={rule3_entries}, min_gap={min_gap_between_rule3}, end_pos={:.2?}, desc={})",
        w.actors[board].position(),
        w.describe(board)
    );
    assert!(recovered_to_rule5 && w.describe(board).contains("rule[5]"), "snowboard must recover cleanly back into riding rule[5] (desc={})", w.describe(board));
    assert!(max_z_above < 10.0, "snowboard recovery must not launch Rayman out of bounds into the sky (max_z_above={max_z_above:.2})");
}

#[test]
fn flash_10_secret_switch_opens_secret_door_on_charged_fist() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "flash_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();
    let sw = w.find("FRG_SwitchPafAccu").expect("FRG_SwitchPafAccu");
    let door = w.find("FRG_SecretDoor").expect("FRG_SecretDoor");
    let sw_pos = w.actors[sw].position();
    // Wait until level-entry intro cutscene & arrival completes (`rule[0|1|2]`)!
    for f in 0..900 {
        w.input.keys.clear();
        if f > 20 && f % 10 == 0 {
            w.input.keys.insert(28);
        }
        w.step(1.0 / 60.0);
        if w.clock.frame > 40
            && w.cine.active_names().is_empty()
            && w.actors[ray]
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| ai.behavior_ref(r))
                .is_some_and(|b| !b.reflex && matches!(b.index, 0 | 1 | 2))
        {
            break;
        }
    }
    w.input.keys.clear();
    // Stand at the edge of the elevated walkway (`~[333.5, -305.0, -114.8]`, right across
    // the shaft from the hanging circular medallion switch `FRG_SwitchPafAccu` at
    // `[333.8, -313.5, -110.8]`), charge the fist (no strafe — `FRG_SwitchPafAccu` clears
    // lock-on bit 38!), jump to medallion height, and release the charged punch!
    let ledge_probe = glam::Vec3::new(333.5, -305.0, -108.0);
    let stand_pt = w
        .collision
        .ray(ledge_probe, ledge_probe - glam::Vec3::Z * 12.0, true)
        .expect("walkway edge facing FRG_SwitchPafAccu")
        .point;
    w.actors[ray].set_position(stand_pt + glam::Vec3::Z * 0.05);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    let to_sw = glam::Vec3::new(sw_pos.x - stand_pt.x, sw_pos.y - stand_pt.y, 0.0).normalize_or(glam::Vec3::NEG_Y);
    for _ in 0..20 {
        w.actors[ray].face(to_sw);
        w.sync_camera(stand_pt - to_sw * 5.0 + glam::Vec3::Z * 2.0, to_sw);
        w.step(1.0 / 60.0);
    }
    let door_start_desc = w.describe(door);
    let sw_start_desc = w.describe(sw);
    let shoot_key = w.controls.key_for("Key_Tirer").or_else(|| w.controls.key_for("Action_Tirer")).unwrap();
    let jump_key = w.controls.key_for("Key_Sauter").or_else(|| w.controls.key_for("Action_Sauter")).unwrap_or(46);
    let mut saw_sw_spin = false;
    let mut saw_door_open = false;
    // Charge fist for 140 ticks, jump at tick 125 so Rayman reaches medallion height,
    // and release the charged fist at jump apex (tick 140); then step long enough for
    // `FRG_SwitchPafAccu.rule[2]` to finish spinning (`Float_1 > 36`) and open `FRG_SecretDoor`.
    for f in 0..500 {
        w.input.keys.clear();
        w.input.pad_buttons.clear();
        if f < 140 {
            w.input.keys.insert(shoot_key);
        }
        if (125..=142).contains(&f) {
            w.input.keys.insert(jump_key);
        }
        let rp = w.actors[ray].position();
        w.sync_camera(rp - to_sw * 5.0 + glam::Vec3::Z * 2.0, to_sw);
        w.step(1.0 / 60.0);
        if w.describe(sw) != sw_start_desc || !w.actors[sw].active {
            saw_sw_spin = true;
        }
        if w.describe(door) != door_start_desc {
            saw_door_open = true;
        }
        if saw_sw_spin && saw_door_open {
            break;
        }
    }
    assert!(
        saw_sw_spin,
        "charged jump-punch must trigger FRG_SwitchPafAccu (stand={stand_pt:.2?}, ray={:.2?}, ray_desc={}, sw={sw_pos:.2?}, sw_desc={}, door_desc={})",
        w.actors[ray].position(),
        w.describe(ray),
        w.describe(sw),
        w.describe(door)
    );
    assert!(
        saw_door_open,
        "triggering FRG_SwitchPafAccu must open FRG_SecretDoor (sw_desc={}, door_desc={})",
        w.describe(sw),
        w.describe(door)
    );
}

#[test]
fn angled_climbing_hugs_slanted_and_overhanging_walls_globally() {
    let Some(dir) = data() else { return };
    use r3_data::level::collision::flags as surface;

    // Test three distinct angled climbable walls across the game:
    // - `mount_50`: slanted climbing wall (`n.z` up to ~0.463)
    // - `wood_19`: ~35°-slanted climbable mesh (`n.z` up to ~0.581)
    // - `tower_10`: overhanging climbable mesh (`n.z` down to ~-0.247)
    let cases = [
        ("mount_50", 0.14f32, 0.50f32),
        ("wood_19", 0.40f32, 0.65f32),
        ("tower_10", -0.35f32, -0.10f32),
    ];

    for (lvl_name, min_nz, max_nz) in cases {
        let level = Level::load(&dir, lvl_name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let chars = Characters::read(&level).unwrap();
        let mut w = World::new(&level, ai.clone(), &chars);
        let ray = w.main_actor.unwrap();

        // Pick a real angled `CLIMBABLE_WALL` triangle from the level collision mesh.
        let col_data = r3_data::level::collision::Collision::read(&level).unwrap();
        let mut target_tri: Option<(glam::Vec3, glam::Vec3)> = None;
        let mut best_area = 0.0f32;
        for inst in &col_data.instances {
            let Some(cmesh) = col_data.meshes.get(&inst.mesh) else { continue };
            let m = glam::Mat4::from_cols_array_2d(&inst.transform);
            for group in &cmesh.triangles {
                let Some(mat) = group.material.and_then(|p| col_data.materials.get(&p)) else { continue };
                if mat.flags() & surface::CLIMBABLE_WALL == 0 {
                    continue;
                }
                for tri in &group.triangles {
                    let a = m.transform_point3(glam::Vec3::from_array(cmesh.vertices[tri[0] as usize]));
                    let b = m.transform_point3(glam::Vec3::from_array(cmesh.vertices[tri[1] as usize]));
                    let c = m.transform_point3(glam::Vec3::from_array(cmesh.vertices[tri[2] as usize]));
                    let cr = (b - a).cross(c - a);
                    let len = cr.length();
                    if len < 1e-4 {
                        continue;
                    }
                    let normal = cr / len;
                    if normal.z < min_nz || normal.z > max_nz {
                        continue;
                    }
                    let area = len * 0.5;
                    if area > best_area {
                        best_area = area;
                        target_tri = Some(((a + b + c) / 3.0, normal));
                    }
                }
            }
        }
        let (tri_c, tri_n) = target_tri.unwrap_or_else(|| panic!("{lvl_name}: no angled CLIMBABLE_WALL tri in [{min_nz}, {max_nz}]"));
        let tangent_up = (glam::Vec3::Z - tri_n * glam::Vec3::Z.dot(tri_n)).normalize();
        // Wait for any level-start arrival script (`ODA_GenArrival`) to release Rayman,
        // or step a few ticks so initial setup finishes cleanly.
        for a in &mut w.actors {
            if a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("ODA_GenArrival")) {
                a.active = false;
            }
        }
        for _ in 0..10 {
            w.step(1.0 / 60.0);
        }
        // Start slightly below triangle center, pressed onto the climbable face in `rule[69]`.
        let start_pos = tri_c - tangent_up * 0.6 + tri_n * 0.42;
        let ray_model = w.actors[ray].mind.as_ref().unwrap().model;
        let r69 = ai.model(ray_model).unwrap().rules[69].at;
        w.actors[ray].set_position(start_pos);
        w.actors[ray].prev_transform = w.actors[ray].transform;
        w.actors[ray].speed = glam::Vec3::ZERO;
        w.actors[ray].face(-tri_n);
        if let Some(m) = w.actors[ray].mind.as_mut() {
            m.rule = Some(r69);
            m.reflex = None;
            m.vars[111] = r3_sim::Value::Bool(false); // Boolean_111: allow free climb
        }
        w.actors[ray].motion.overrides.set_flag(r3_sim::dynamics::mech::GRAVITY, false);
        w.actors[ray].motion.overrides.set_flag(r3_sim::dynamics::mech::CLIMBING, true);
        w.actors[ray].motion.overrides.set_flag(r3_sim::dynamics::mech::COLLISION, true);
        let horiz_n = glam::Vec3::new(tri_n.x, tri_n.y, 0.0).normalize();
        // Horizontal direction of the slant as you climb upward:
        // positive `n.z` leans back (`-horiz_n`), negative overhang leans out (`+horiz_n`).
        let expected_horiz_dir = glam::Vec3::new(tangent_up.x, tangent_up.y, 0.0).normalize();

        let p0 = w.actors[ray].position();
        let mut max_normal_gap = 0.0f32;
        for _ in 0..25 {
            w.input.stick = [0.0, 1.0];
            w.sync_camera(w.actors[ray].position() + horiz_n * 6.0, -horiz_n);
            w.step(1.0 / 60.0);
            let dp = w.actors[ray].position() - tri_c;
            max_normal_gap = max_normal_gap.max(dp.dot(tri_n).abs());
        }
        let p1 = w.actors[ray].position();
        let delta = p1 - p0;
        let horiz_prog = glam::Vec3::new(delta.x, delta.y, 0.0).dot(expected_horiz_dir);
        assert!(
            delta.z > 0.25 && horiz_prog > 0.05 && max_normal_gap < 1.35,
            "{lvl_name}: angled climb (n={tri_n:.2?}) must follow 3D tangent (dz={:.2}, horiz_prog={:.2}, max_gap={:.2}, rule={})",
            delta.z,
            horiz_prog,
            max_normal_gap,
            w.describe(ray)
        );
    }
}

#[test]
fn mount_4x_trough_rule6_unstick_and_widened_gem_pickup() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "mount_4x").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);

    // Let `ODA_GenArrival` release `StdCamer`, then mount the `mount_4x` snowboard (`Mic_mSnowSurf`)
    // and let it reach riding `rule[5]`.
    let ray = w.main_actor.unwrap();
    let surf = w
        .actors
        .iter()
        .position(|a| a.model.as_deref() == Some("Mic_mSnowSurf"))
        .expect("mount_4x Mic_mSnowSurf snowboard actor");
    for a in &mut w.actors {
        if a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("ODA_GenArrival")) {
            a.active = false;
        }
    }
    for _ in 0..40 {
        w.step(1.0 / 60.0);
    }
    let bpos = w.actors[surf].position();
    w.actors[ray].set_position(bpos);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..480 {
        w.step(1.0 / 60.0);
        if w.describe(surf).contains("rule[5]") && w.main_actor == Some(surf) {
            break;
        }
    }
    assert_eq!(w.main_actor, Some(surf), "Mic_mSnowSurf must become main actor in mount_4x");

    // 1. Place `Mic_mSnowSurf` right at the exact trough spot `(1034.28, -243.27, -253.21)`
    //    in `Mic_mSnowSurf.rule[6]` where `FixePositionPersoWithInterpol` + `ProposeSpeedY`
    //    previously deadlocked Rayman motionless forever.
    let surf_model = w.actors[surf].mind.as_ref().unwrap().model;
    let r6 = ai.model(surf_model).unwrap().rules[6].at;
    let start_pos = glam::Vec3::new(1034.28, -243.27, -253.21);
    w.actors[surf].set_position(start_pos);
    w.actors[surf].prev_transform = w.actors[surf].transform;
    if let Some(m) = w.actors[surf].mind.as_mut() {
        m.rule = Some(r6);
        m.vars[10] = r3_sim::Value::Float(-24.0);
        m.vars[23] = r3_sim::Value::Float(1.0);
        // Set `Vector_9` (track tangent along the trough at `(1034,-243,-253)` -> `+X`).
        m.vars[9] = r3_sim::Value::Vector(glam::Vec3::X);
    }
    if let Some(cam) = w.find("StdCamer") {
        let cam_pos = start_pos + glam::Vec3::new(-4.0, 0.0, 2.0);
        w.actors[cam].set_position(cam_pos);
        w.actors[cam].face(glam::Vec3::X);
        w.camera.position = cam_pos;
        w.camera.target = start_pos + glam::Vec3::new(4.0, 0.0, 1.0);
    }
    // Hands-off (`stick = [0, 0]`): in the curving half-pipe `Float_23` throttles to 0.2
    // (~6.4 u/s) unless the player leans into the turn, so 180 ticks (3s) travels ~18-20u
    // instead of stalling dead at 0.00u as before.
    for _ in 0..180 {
        w.step(1.0 / 60.0);
    }
    let end_pos = w.actors[surf].position();
    let traveled = end_pos.distance(start_pos);
    assert!(
        traveled > 15.0,
        "Mic_mSnowSurf.rule[6] must glide smoothly through the snow trough instead of stalling at (1034,-243,-253) (traveled={traveled:.2}, end={end_pos:.2?}, state={})",
        w.describe(surf)
    );

    // 2. Widened gem collection hitbox in `mount_4x`:
    //    Switch back to `rule[5]` (regular riding, not `rule[6]`'s trough snap) and place
    //    `Mic_mSnowSurf` 3.8u laterally from an active CheapList gem (beyond original 2.0u).
    let r5 = ai.model(surf_model).unwrap().rules[5].at;
    w.actors[surf].mind.as_mut().unwrap().rule = Some(r5);
    let list_idx = w
        .cheap_lists
        .iter()
        .position(|l| l.items.iter().any(|it| it.active))
        .expect("mount_4x must have active CheapList gems");
    let gem_idx = w.cheap_lists[list_idx].items.iter().position(|it| it.active).unwrap();
    let gem_pos = w.cheap_lists[list_idx].items[gem_idx].position;
    w.actors[surf].set_position(gem_pos + glam::Vec3::new(0.0, 3.8, 0.0));
    w.actors[surf].prev_transform = w.actors[surf].transform;
    w.actors[surf].speed = glam::Vec3::ZERO;
    for _ in 0..10 {
        w.step(1.0 / 60.0);
        if !w.cheap_lists[list_idx].items[gem_idx].active {
            break;
        }
    }
    assert!(
        !w.cheap_lists[list_idx].items[gem_idx].active,
        "mount_4x CheapList gem at 3.8u lateral offset must be collected with widened hitbox"
    );

    // 3. Standalone `Mic_pickup_green` (`NIK_mPickup`) at 3.8u offset must also collect cleanly.
    if let Some(green) = w.find("Mic_pickup_green") {
        let gp = w.actors[green].position();
        w.actors[surf].set_position(gp + glam::Vec3::new(0.0, 3.8, 0.0));
        w.actors[surf].prev_transform = w.actors[surf].transform;
        w.actors[surf].speed = glam::Vec3::ZERO;
        for _ in 0..10 {
            w.step(1.0 / 60.0);
        }
        assert!(
            w.describe(green).contains("rule[8]") || (w.actors[green].custom_bits & (1u64 << 32)) != 0,
            "mount_4x Mic_pickup_green at 3.8u offset must be collected (desc={})",
            w.describe(green)
        );
    }
}

#[test]
fn mount_50_courtyard_enemies_spawn_and_sequence_cannot_stall() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "mount_50").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);

    let seq = w.find("PSY_SequenceMount50_I1").expect("PSY_SequenceMount50_I1");
    let ray = w.main_actor.unwrap();
    let courtyard_wave1 = [
        "PSY_YAM_M_CagouSnipeBase_endword01",
        "PSY_YAM_M_CagouSnipeBase_96",
        "PSY_LAU_mCagArtilleur_I1_dogdick",
        "PSY_LAU_mCagArtilleur_dogdik2",
        "PSY_YAM_mBombarde_01",
    ];

    // Step 1 second so `PSY_SequenceMount50.rule[0]` hides all courtyard enemies.
    for _ in 0..60 {
        w.step(1.0 / 60.0);
    }
    for name in courtyard_wave1 {
        let id = w.find(name).unwrap();
        assert!(!w.actors[id].visible(), "{name} starts hidden by PSY_SequenceMount50.rule[0]");
    }

    // 1. Verify `rule[13]` (waiting on `ShowBossFly`) never stalls once TwinBF is dead (`bit 34`).
    let seq_model = w.actors[seq].mind.as_ref().unwrap().model;
    let r13 = ai.model(seq_model).unwrap().rules[13].at;
    w.actors[seq].mind.as_mut().unwrap().rule = Some(r13);
    let t1 = w.find("PSY_SET_mTwinBF_I1").unwrap();
    w.actors[t1].custom_bits |= 1u64 << 33;
    w.step(1.0 / 60.0);
    assert!(
        w.describe(seq).contains("rule[5]"),
        "PSY_SequenceMount50.rule[13] must advance to rule[5] once TwinBF is dead/fighting (got {})",
        w.describe(seq)
    );

    // 2. Verify entering the courtyard (`155, 215, 150`, inside `AHO_mGenSoundFightMulti_10Sn01`)
    //    while `mongolfiere` is still alive immediately unhides all 5 Wave-1 courtyard enemies
    //    and advances `PSY_SequenceMount50` to `rule[12]`.
    let r7 = ai.model(seq_model).unwrap().rules[7].at;
    w.actors[seq].mind.as_mut().unwrap().rule = Some(r7);
    w.actors[ray].set_position(glam::Vec3::new(155.0, 215.0, 150.0));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..10 {
        w.step(1.0 / 60.0);
    }
    assert!(
        w.describe(seq).contains("rule[12]"),
        "entering mount_50 courtyard must advance PSY_SequenceMount50 to rule[12] (got {})",
        w.describe(seq)
    );
    for name in courtyard_wave1 {
        let id = w.find(name).unwrap();
        assert!(
            w.actors[id].visible() && (w.actors[id].custom_bits & (1u64 << 16)) == 0,
            "{name} must be visible and awake when Rayman enters the mount_50 courtyard"
        );
    }
}

#[test]
fn first_person_look_stays_enabled_on_ground_while_stdcam_rule9_runs() {
    let Some(dir) = data() else { return };
    for level_name in ["Fact_40", "wood_19"] {
        let level = Level::load(&dir, level_name).unwrap();
        let ai = Arc::new(Ai::read(&level).unwrap());
        let chars = Characters::read(&level).unwrap();
        let mut w = World::new(&level, ai, &chars);
        let ray = w.main_actor.unwrap();
        let cam = w.find("StdCamer").expect("StdCamer");
        // Settle onto ground and wait until Rayman is steadily playable.
        let mut ready_streak = 0usize;
        for _ in 0..900 {
            w.step(1.0 / 60.0);
            if w.can_first_person_look() {
                ready_streak += 1;
                if ready_streak >= 30 {
                    break;
                }
            } else {
                ready_streak = 0;
            }
        }
        assert!(
            ready_streak >= 30,
            "{level_name}: should allow first-person on ground before look (scripted={}, vis={}, bits={:#x}, u4={:?}, cam={})",
            w.is_camera_scripted(),
            w.actors[ray].visible(),
            w.actors[ray].custom_bits,
            w.actors[ray].mind.as_ref().and_then(|m| m.vars.get(4)).map(|v| v.int()),
            w.describe(cam),
        );
        let look_key = w.controls.key_for("Key_Camera_Look");
        let mut entered_rule9 = false;
        let mut saw_ubyte4_1 = false;
        for tick in 0..120 {
            let pos = w.actors[ray].position();
            let eye = pos + glam::Vec3::Z * 1.65;
            let fwd = w.actors[ray].sighting().normalize_or(glam::Vec3::X);
            w.set_first_person_look(Some((eye, fwd, 1.0)));
            w.input = r3_sim::Input::default();
            if let Some(k) = look_key {
                w.input.keys.insert(k);
            }
            w.step(1.0 / 60.0);
            if w.describe(cam).contains("rule[9]") {
                entered_rule9 = true;
            }
            let ubyte4 = w.actors[ray].mind.as_ref().and_then(|m| m.vars.get(4)).map(|v| v.int());
            if ubyte4 == Some(1) {
                saw_ubyte4_1 = true;
            }
            assert!(
                w.can_first_person_look(),
                "{level_name} tick {tick}: first-person must NOT self-cancel on ground (cam={}, ray={}, UByte_4={ubyte4:?}, scripted={})",
                w.describe(cam),
                w.describe(ray),
                w.is_camera_scripted(),
            );
            assert!(
                !w.is_camera_scripted(),
                "{level_name} tick {tick}: StdCam.rule[9] must not flag camera as scripted cutscene",
            );
        }
        assert!(entered_rule9, "{level_name}: StdCamer should have entered Look Mode StdCam.rule[9] while standing on ground");
        assert!(saw_ubyte4_1, "{level_name}: StdCam.rule[9] should have incremented Rayman.UByte_4 to 1");
        // External lock on top (`UByte_4 = 2`, e.g. cutscene triggering during look mode) must still disable first-person.
        if let Some(m) = w.actors[ray].mind.as_mut() {
            m.vars[4] = r3_sim::Value::Int(2);
        }
        assert!(!w.can_first_person_look(), "{level_name}: external UByte_4 lock must still disable first-person");
    }
}

#[test]
fn mount_4x_ending_breaks_ice_and_drops_rayman_and_globox_through() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "mount_4x").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let world_actor = w.find("World").unwrap();
    let surf = w.find("Mic_mSnowSurf_I1").unwrap();
    let glob = w.find("Mic_mIceGlob_I1").unwrap();
    let wp2_ptr = w.actors[world_actor].mind.as_ref().unwrap().vars[2].ptr().unwrap();
    let wp2_pos = w.waypoints[&wp2_ptr].position;
    let spo16_ptr = w.actors[world_actor].mind.as_ref().unwrap().vars[16].ptr().unwrap();
    let spo16 = w.spos.iter().position(|s| s.at == spo16_ptr).unwrap();

    // Mount snowboard normally.
    for _ in 0..40 {
        w.step(1.0 / 60.0);
    }
    let ray = w.main_actor.unwrap();
    let bpos = w.actors[surf].position();
    w.actors[ray].set_position(bpos);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    for _ in 0..480 {
        w.step(1.0 / 60.0);
        if w.describe(surf).contains("rule[5]") {
            break;
        }
    }

    // 1. Trigger WP2 (with Globox behind Rayman -> win -> ice break `rule[4]` -> `rule[7]` -> `rule[3]`).
    w.actors[surf].set_position(wp2_pos);
    w.actors[surf].prev_transform = w.actors[surf].transform;
    w.actors[surf].face(glam::Vec3::X);
    w.actors[glob].set_position(wp2_pos - glam::Vec3::new(30.0, 0.0, 0.0));
    w.actors[glob].prev_transform = w.actors[glob].transform;
    w.actors[glob].face(glam::Vec3::X);

    let mut pos_at_break = glam::Vec3::ZERO;
    let mut glob_at_break = glam::Vec3::ZERO;
    let mut min_surf_z = f32::INFINITY;
    let mut min_glob_z = f32::INFINITY;
    let mut saw_rule7 = false;
    for _ in 0..380 {
        w.step(1.0 / 60.0);
        let sp = w.actors[surf].position();
        let gp = w.actors[glob].position();
        let wdesc = w.describe(world_actor);
        if wdesc.contains("rule[7]") && !saw_rule7 {
            saw_rule7 = true;
            pos_at_break = sp;
            glob_at_break = gp;
        }
        if saw_rule7 {
            min_surf_z = min_surf_z.min(sp.z);
            min_glob_z = min_glob_z.min(gp.z);
        }
        if w.game_flow.pending_map.is_some() {
            break;
        }
    }
    assert!(
        w.spos[spo16].flags & 1 != 0,
        "Levelmount_4x.rule[7] must disable collision on breakable ice SuperObject_16 (flags={:#x})",
        w.spos[spo16].flags
    );

    // 2. Also verify full trough traversal from WP5 all the way to WP2.
    let mut wt = World::new(&level, ai.clone(), &chars);
    for _ in 0..40 {
        wt.step(1.0 / 60.0);
    }
    let rayt = wt.main_actor.unwrap();
    let bpt = wt.actors[surf].position();
    wt.actors[rayt].set_position(bpt);
    wt.actors[rayt].prev_transform = wt.actors[rayt].transform;
    for _ in 0..480 {
        wt.step(1.0 / 60.0);
        if wt.describe(surf).contains("rule[5]") {
            break;
        }
    }
    let wp5_ptr = wt.actors[surf].mind.as_ref().unwrap().vars[5].ptr().unwrap();
    let wp5_pos = wt.waypoints[&wp5_ptr].position;
    let surf_model = wt.actors[surf].mind.as_ref().unwrap().model;
    let r6 = ai.model(surf_model).unwrap().rules[6].at;
    wt.actors[surf].mind.as_mut().unwrap().rule = Some(r6);
    wt.actors[surf].set_position(wp5_pos);
    wt.actors[surf].prev_transform = wt.actors[surf].transform;
    wt.actors[surf].face((wp2_pos - wp5_pos).normalize());
    wt.actors[surf].speed = (wp2_pos - wp5_pos).normalize() * 25.0;
    wt.actors[glob].set_position(wp5_pos - glam::Vec3::new(40.0, 0.0, 0.0));
    wt.actors[glob].prev_transform = wt.actors[glob].transform;
    let mut min_d_wp2 = f32::INFINITY;
    let mut triggered_from_trough = false;
    for _ in 0..3000 {
        wt.step(1.0 / 60.0);
        let sp = wt.actors[surf].position();
        let d2 = sp.distance(wp2_pos);
        min_d_wp2 = min_d_wp2.min(d2);
        if !wt.describe(world_actor).contains("rule[1]") {
            triggered_from_trough = true;
            break;
        }
    }

    assert!(saw_rule7, "Levelmount_4x must enter rule[7] ice-break");
    assert!(
        (1422.0..=1430.5).contains(&pos_at_break.x),
        "Rayman must stop on top of breakable ice SuperObject_16 (x in 1422..1430), got {pos_at_break:.2?}"
    );
    assert!(
        min_surf_z < pos_at_break.z - 15.0,
        "Rayman must fall through broken ice (start z={:.2}, min z={min_surf_z:.2})",
        pos_at_break.z
    );
    assert!(
        min_glob_z < glob_at_break.z - 15.0,
        "Globox must fall through broken ice (start z={:.2}, min z={min_glob_z:.2})",
        glob_at_break.z
    );
    assert_eq!(w.game_flow.pending_map.as_deref(), Some("fact_40"));
    assert!(triggered_from_trough, "riding trough rule[6] from WP5 must reach WP2 (min_d={min_d_wp2:.2})");
}

#[test]
fn fact_34_spawn_stays_on_ground_without_falling_through() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Fact_34").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut world = World::new(&level, ai.clone(), &chars);
    let ray = world.main_actor.unwrap();
    let mut reached_play = false;
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        let z = world.actors[ray].position().z;
        assert!(z > -12.0, "Fact_34 spawn must not walk underground or fall through floor (z={z:.2})");
        let rule = world.actors[ray]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .map(|b| b.index);
        if rule == Some(1) && world.actors[ray].motion.on_ground {
            reached_play = true;
            break;
        }
    }
    assert!(reached_play, "Fact_34 spawn must complete arrival cutscene standing on ground in rule[1]");
}

#[test]
fn fact_55_ladder_top_vaults_onto_upper_ledge() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Fact_55").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();
    // Skip arrival cutscene cleanly until rule[1].
    for tick in 0..360 {
        if tick == 20 { w.input.keys.insert(28); } else { w.input.keys.remove(&28); }
        w.step(1.0 / 60.0);
        let r = w.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)).map(|b| b.index);
        if r == Some(1) && tick > 30 {
            break;
        }
    }
    // Locate Fact_55's first narrow vertical ladder (`flags & 0x48 == 0x48`, top ledge
    // `z ≈ -50.24`) as a single instance (avoiding merging multiple distant ladders).
    let col = r3_data::level::collision::Collision::read(&level).unwrap();
    let mut best_ladder: Option<(glam::Vec3, glam::Vec3, glam::Vec3)> = None;
    for inst in &col.instances {
        let m = glam::Mat4::from_cols_array_2d(&inst.transform);
        let nmat = glam::Mat3::from_mat4(m).inverse().transpose();
        let mesh = &col.meshes[&inst.mesh];
        let mut lo = glam::Vec3::splat(f32::INFINITY);
        let mut hi = glam::Vec3::splat(f32::NEG_INFINITY);
        let mut n_sum = glam::Vec3::ZERO;
        let mut found = false;
        for group in &mesh.triangles {
            let flags = group.material.and_then(|p| col.materials.get(&p)).map_or(0, |m| m.flags());
            if flags & 0x48 == 0x48 {
                for (ti, tri) in group.triangles.iter().enumerate() {
                    let a = m.transform_point3(glam::Vec3::from(mesh.vertices[tri[0] as usize]));
                    let b = m.transform_point3(glam::Vec3::from(mesh.vertices[tri[1] as usize]));
                    let c = m.transform_point3(glam::Vec3::from(mesh.vertices[tri[2] as usize]));
                    for p in [a, b, c] {
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                    let n = group
                        .normals
                        .get(ti)
                        .map(|&vn| (nmat * glam::Vec3::from(vn)).normalize_or_zero())
                        .unwrap_or_else(|| (b - a).cross(c - a).normalize_or_zero());
                    n_sum += n;
                    found = true;
                }
            }
        }
        if found && hi.z < -45.0 && (hi.z - lo.z) > 4.0 {
            best_ladder = Some((lo, hi, n_sum));
            break;
        }
    }
    let (lo, hi, n_sum) = best_ladder.expect("Fact_55 must contain the -50.24 narrow ladder");
    let n = glam::Vec3::new(n_sum.x, n_sum.y, 0.0).normalize();
    let dir_in = -n;
    let mid_xy = glam::Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, 0.0);
    let start = glam::Vec3::new(mid_xy.x + n.x * 1.0, mid_xy.y + n.y * 1.0, hi.z - 4.5);
    let yaw = (-dir_in.x).atan2(dir_in.y);
    w.actors[ray].transform = glam::Mat4::from_translation(start) * glam::Mat4::from_rotation_z(yaw);
    w.actors[ray].speed = glam::Vec3::ZERO;
    w.actors[ray].motion.on_ground = false;
    w.input.stick = [0.0, 1.0];
    w.input.world_stick = dir_in;

    let mut landed_top = false;
    let mut max_z = start.z;
    for _ in 0..220 {
        w.step(1.0 / 60.0);
        let p = w.actors[ray].position();
        max_z = max_z.max(p.z);
        if w.actors[ray].motion.on_ground && p.z > hi.z - 1.2 {
            landed_top = true;
            break;
        }
    }
    assert!(
        landed_top && max_z > hi.z + 0.5,
        "Fact_55 ladder top must vault cleanly onto the upper ledge (hi.z={:.2}, max_z={max_z:.2}, pos={:.2?})",
        hi.z,
        w.actors[ray].position()
    );
}

#[test]
fn fact_22_climbable_walls_climb_and_vault_without_ceiling_bonk() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Fact_22").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let jump_key = World::new(&level, ai.clone(), &chars).controls.key_for("Action_Sauter").unwrap_or(57);

    let spawn_ready = |pos: glam::Vec3, dir_in: glam::Vec3| -> (World, usize) {
        let mut w = World::new(&level, ai.clone(), &chars);
        let ray = w.main_actor.unwrap();
        for tick in 0..900 {
            if tick == 20 { w.input.keys.insert(28); } else { w.input.keys.remove(&28); }
            w.step(1.0 / 60.0);
            let r = w.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)).map(|b| b.index);
            if r == Some(1) && tick > 60 {
                break;
            }
        }
        let yaw = (-dir_in.x).atan2(dir_in.y);
        w.actors[ray].transform = glam::Mat4::from_translation(pos) * glam::Mat4::from_rotation_z(yaw);
        w.actors[ray].speed = glam::Vec3::ZERO;
        w.actors[ray].motion.on_ground = false;
        w.input.stick = [0.0, 1.0];
        w.input.world_stick = dir_in;
        (w, ray)
    };

    // 1. Mid-tower climbable wall (`x ≈ 43.3, y ≈ -33.0, z ≈ 148..153`, facing `-Y`):
    // climbing & jumping up past wall seams must never report phantom ceiling bonks.
    {
        let dir_in = glam::Vec3::new(0.05, -1.0, 0.0).normalize();
        let (mut w, ray) = spawn_ready(glam::Vec3::new(43.3, -33.0, 148.8), dir_in);
        let mut jumped = false;
        let mut max_z = 148.8f32;
        let mut false_ceilings = 0usize;
        for _ in 0..110 {
            let cur_rule = w.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)).map(|b| b.index);
            if !jumped && cur_rule == Some(48) && w.actors[ray].position().z >= 149.2 {
                w.input.keys.insert(jump_key);
                jumped = true;
            } else if jumped {
                w.input.keys.remove(&jump_key);
            }
            w.step(1.0 / 60.0);
            max_z = max_z.max(w.actors[ray].position().z);
            if w.actors[ray].motion.report.ceiling.is_some() {
                false_ceilings += 1;
            }
        }
        assert_eq!(false_ceilings, 0, "vertical climbable wall seam must never trigger phantom ceiling bonks");
        assert!(max_z > 153.2, "jumping near top of Fact_22 vertical wall must clear cleanly (max_z={max_z:.2})");
    }

    // 2. Rising-lava top climbable wall (`x ≈ 2.6, y ≈ -61.5, z ≈ 230..239`, top floor `z = 238.46`):
    // both holding UP and pressing Jump near the top must vault cleanly onto the top floor.
    for do_jump in [false, true] {
        let dir_in = glam::Vec3::new(-1.0, 0.0, 0.0);
        let (mut w, ray) = spawn_ready(glam::Vec3::new(2.6, -61.5, 230.5), dir_in);
        let mut jumped = false;
        let mut landed_top = false;
        let mut max_z = 230.5f32;
        for _ in 0..190 {
            let cur_rule = w.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)).map(|b| b.index);
            if do_jump && !jumped && cur_rule == Some(48) && w.actors[ray].position().z >= 230.8 {
                w.input.keys.insert(jump_key);
                jumped = true;
            } else if jumped {
                w.input.keys.remove(&jump_key);
            }
            w.step(1.0 / 60.0);
            let p = w.actors[ray].position();
            max_z = max_z.max(p.z);
            if w.actors[ray].motion.on_ground && p.z > 238.0 {
                landed_top = true;
                break;
            }
        }
        assert!(
            landed_top && max_z > 239.5,
            "Fact_22 rising-lava top wall (do_jump={do_jump}) must vault cleanly onto 238.46 floor (max_z={max_z:.2}, pos={:.2?})",
            w.actors[ray].position()
        );
    }
}

#[test]
fn fact_55_moving_platform_does_not_double_carry_rayman() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Fact_55").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();
    for tick in 0..360 {
        if tick == 20 { w.input.keys.insert(28); } else { w.input.keys.remove(&28); }
        w.step(1.0 / 60.0);
        let r = w.actors[ray].mind.as_ref().and_then(|m| m.rule).and_then(|r| ai.behavior_ref(r)).map(|b| b.index);
        if r == Some(1) && tick > 30 {
            break;
        }
    }
    // Find an active moving platform SPO (`spos` whose translation is moving continuously)
    // and place Rayman on top of it: Rayman must track the platform 1:1 (not 2x).
    let before: Vec<glam::Vec3> = w.spos.iter().map(|s| s.world.w_axis.truncate()).collect();
    for _ in 0..10 {
        w.step(1.0 / 60.0);
    }
    let moving_spo = w
        .spos
        .iter()
        .enumerate()
        .find_map(|(i, s)| {
            let dp = (s.world.w_axis.truncate() - before[i]).length();
            (s.visible() && dp > 0.25 && dp < 4.0).then_some(i)
        });
    let Some(spo_idx) = moving_spo else { return };
    // Probe the top surface of that moving SPO.
    let spo_pos = w.spos[spo_idx].world.w_axis.truncate();
    let top_hit = w.collision.ray_where(
        spo_pos + glam::Vec3::Z * 12.0,
        spo_pos - glam::Vec3::Z * 6.0,
        true,
        |_| true,
    );
    let Some(hit) = top_hit.filter(|h| h.mover == Some(spo_idx) && h.normal.z > 0.7) else { return };
    w.actors[ray].transform = glam::Mat4::from_translation(hit.point + glam::Vec3::Z * 0.05);
    w.actors[ray].speed = glam::Vec3::ZERO;
    w.actors[ray].motion.on_ground = true;
    w.input.stick = [0.0, 0.0];
    w.input.world_stick = glam::Vec3::ZERO;
    w.step(1.0 / 60.0);

    let ray_start = w.actors[ray].position();
    let spo_start = w.spos[spo_idx].world.w_axis.truncate();
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    let ray_dp = (w.actors[ray].position() - ray_start).truncate();
    let spo_dp = (w.spos[spo_idx].world.w_axis.truncate() - spo_start).truncate();
    if spo_dp.length() > 0.3 {
        let ratio = ray_dp.length() / spo_dp.length();
        assert!(
            (0.75..=1.25).contains(&ratio),
            "Rayman on moving Fact_55 platform must move 1:1 with platform, not 2x (ray_dp={ray_dp:.2?}, spo_dp={spo_dp:.2?}, ratio={ratio:.2})"
        );
    }
}

#[test]
fn tower_10_gore02_gate_locks_shut_and_bad_kart_stays_in_arena() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_10").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);

    let ray = w.main_actor.unwrap();
    let world_i = w.find("World").unwrap();
    let door_i = w.find("PSY_NIK_mSpoAutomaticDoor_gore02").unwrap();
    let kart_i = w.find("PSY_Mic_mRayKart_hrolkgore").unwrap();

    // Skip level intro cutscene.
    for tick in 0..120 {
        if tick == 10 { w.input.keys.insert(28); } else { w.input.keys.remove(&28); }
        w.step(1.0 / 60.0);
    }

    // 1. Trigger `World.RULE[8] -> RULE[9]` (the Hrolks arena gate opening + cutscene + closing):
    // `PSY_NIK_mSpoAutomaticDoor_gore02` opens to z=12.50, then closes back to z=4.50 with bit 28
    // set, waits 1s in `REFLEX[2]` `TIME_FrozenWait(1000)` without `RULE[1]` re-opening it, and
    // kills itself so `SPO node=294` remains permanently shut at z=4.50.
    let wm = w.actors[world_i].mind.as_ref().unwrap().model;
    let r8 = ai.model(wm).unwrap().rules[8].at;
    w.actors[world_i].mind.as_mut().unwrap().rule = Some(r8);
    w.actors[ray].transform = glam::Mat4::from_translation(glam::Vec3::new(-35.4, 54.1, 0.0));

    let mut saw_open = false;
    for _ in 0..700 {
        w.step(1.0 / 60.0);
        let z = w.spos.iter().find(|s| s.node == 294).unwrap().world.w_axis.z;
        if z > 12.0 {
            saw_open = true;
        }
    }
    let final_gate_z = w.spos.iter().find(|s| s.node == 294).unwrap().world.w_axis.z;
    assert!(saw_open, "Tower_10 gore02 gate must open for the Hrolks cutscene");
    assert!(
        (final_gate_z - 4.50).abs() < 0.15 && !w.actors[door_i].active,
        "Tower_10 gore02 gate must close and lock permanently at z=4.50 after cutscene (z={final_gate_z:.2}, door_active={})",
        w.actors[door_i].active
    );

    // 2. Wake & board `PSY_Mic_mRayKart_hrolkgore` and trace `ALW_BadKart` for 60 seconds (3600 ticks):
    // it must spawn cleanly, stay grounded on the arena floor (never rocket upward via tilted
    // `z_axis` projection), and never escape past the closed arena gate.
    w.actors[kart_i].spo_flags &= !3;
    w.actors[kart_i].custom_bits &= !0x1a000;
    w.actors[kart_i].transform = glam::Mat4::from_translation(glam::Vec3::new(-24.4, 69.8, 0.1));
    w.actors[ray].transform = glam::Mat4::from_translation(glam::Vec3::new(-24.4, 69.8, 0.1));

    let mut bad_idx = None;
    let mut bad_min_z = f32::INFINITY;
    let mut bad_max_z = f32::NEG_INFINITY;
    let mut bad_behind_gate = None;
    for tick in 0..3600 {
        w.step(1.0 / 60.0);
        if tick == 10 {
            w.actors[ray].transform = glam::Mat4::from_translation(w.actors[kart_i].position());
        }
        if bad_idx.is_none() {
            let bad_ptr = w.actors[kart_i]
                .mind
                .as_ref()
                .and_then(|m| m.vars.get(17))
                .and_then(|v| match *v { r3_sim::Value::Ptr(p) => p, _ => None });
            bad_idx = bad_ptr.and_then(|p| w.actors.iter().position(|a| a.data == p));
        }
        if let Some(bi) = bad_idx {
            let bp = w.actors[bi].position();
            bad_min_z = bad_min_z.min(bp.z);
            bad_max_z = bad_max_z.max(bp.z);
            if bp.x > 8.0 && bp.y > 81.0 && bad_behind_gate.is_none() {
                bad_behind_gate = Some((tick, bp));
            }
        }
    }
    let bi = bad_idx.expect("Tower_10 PSY_Mic_mRayKart_hrolkgore must spawn ALW_BadKart");
    assert!(w.actors[bi].active && w.actors[bi].visible(), "ALW_BadKart must remain active and visible");
    assert!(
        bad_min_z > -1.0 && bad_max_z < 3.5,
        "ALW_BadKart must stay on the arena floor instead of launching skyward (z={bad_min_z:.2}..{bad_max_z:.2})"
    );
    assert!(
        bad_behind_gate.is_none(),
        "ALW_BadKart must not escape behind the closed gore02 gate (breach={bad_behind_gate:.2?})"
    );

    // 3. `PSY_NIK_mSpoBreakDoor_ForceEND` has a corrupted `(0, 0, 22.819)` entry in
    // `VectorArray_14[3]`; `World::new` must clear it so `SPO node=306` stays at its
    // breakable door rest position `(-79.72, 0.08, 22.80)` instead of floating in the
    // rotating sail lift room `(0, 0, 22.82)`.
    let door_shard = w.spos.iter().find(|s| s.node == 306).expect("Tower_10 breakdoor shard node=306");
    let shard_pos = door_shard.world.w_axis.truncate();
    assert!(
        shard_pos.distance(glam::Vec3::new(-79.72, 0.08, 22.80)) < 1.0,
        "Tower_10 breakdoor shard node=306 must stay at its door, not float at (0,0,22.8) (pos={shard_pos:.2})"
    );
}

#[test]
fn tower_20_parked_hidden_hoodstormers_are_untargetable_and_unhittable_until_spawned() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_20").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);

    // Skip intro cutscene until Rayman enters normal play (`rule[1]`, !cinemascope).
    for tick in 0..240 {
        if tick == 10 { w.input.keys.insert(28); } else { w.input.keys.remove(&28); }
        w.step(1.0 / 60.0);
        if !w.cinemascope && tick > 20 {
            break;
        }
    }

    let ray = w.main_actor.unwrap();
    let i1 = w.find("PSY_NIN_m_NewStic_I1").unwrap();
    let i4 = w.find("PSY_NIN_m_NewStic_I4").unwrap();
    assert!(!w.actors[i1].visible() && w.actors[i1].is_parked_hidden(), "I1 must start parked hidden");
    assert!(!w.actors[i4].visible() && w.actors[i4].is_parked_hidden(), "I4 must start parked hidden");

    // Stand right next to parked hidden `I1` on the circular pillar, hold Lock-On (Strafe),
    // and fire punches directly at it: Rayman must NOT lock onto invisible parked enemies,
    // punches must NOT wake their AI or spawn Black Lums while hidden.
    let pil = glam::Vec3::new(1.2, 1.3, -275.8);
    let to_i1 = (w.actors[i1].position() - pil).normalize();
    w.actors[ray].transform = glam::Mat4::from_translation(pil);
    w.actors[ray].face(to_i1);
    w.actors[ray].prev_transform = w.actors[ray].transform;
    w.actors[ray].speed = glam::Vec3::ZERO;
    w.cheats.one_hit_kill = true;
    w.input.keys.insert(157);
    w.input.pad_buttons.insert(17);

    let mut locked_hidden = None;
    for tick in 0..90 {
        if tick == 20 {
            w.input.keys.insert(57);
            w.input.pad_buttons.insert(15);
        } else if tick == 24 {
            w.input.keys.remove(&57);
            w.input.pad_buttons.remove(&15);
        }
        w.step(1.0 / 60.0);
        if let Some(m) = w.actors[ray].mind.as_ref() {
            for &slot in &[147usize, 152] {
                if let Some(p) = m.vars.get(slot).and_then(|v| v.ptr()) {
                    if let Some(t) = w.actors.iter().find(|a| a.data == p) {
                        if !t.visible() {
                            locked_hidden = Some(t.name.clone());
                        }
                    }
                }
            }
        }
    }
    assert!(
        locked_hidden.is_none(),
        "Rayman must not lock onto parked invisible Hoodstormers (locked={locked_hidden:?})"
    );
    assert!(
        w.actors[i1].active && w.actors[i1].is_parked_hidden() && w.actors[i1].custom_bits & (1 << 16) != 0,
        "Punching toward parked hidden I1 must not wake or damage it"
    );
    let dark_lums = w.actors.iter().filter(|a| a.active && !a.template && a.model.as_deref() == Some("ODA_mDarkLum")).count();
    assert_eq!(dark_lums, 0, "Attacking near parked hidden Hoodstormers must not spawn Black Lums");

    // Once `Leveltower_20` legitimately unhides wave 1 (`I1` & `I2`), `I1` becomes visible
    // and lockable, while wave 2 (`I4`) remains parked and untargetable.
    let world_i = w.find("World").unwrap();
    if let Some(m) = w.actors[world_i].mind.as_mut() {
        m.vars[2] = r3_sim::Value::Int(3);
    }
    let pwr = w.find("PSY_YAM_mPowerz_helicotoplate").unwrap();
    w.actors[pwr].custom_bits |= 1u64 << 32;
    for _ in 0..10 {
        w.step(1.0 / 60.0);
    }
    assert!(w.actors[i1].visible() && !w.actors[i1].is_parked_hidden(), "Wave 1 I1 must become visible when spawned");
    assert!(!w.actors[i4].visible() && w.actors[i4].is_parked_hidden(), "Wave 2 I4 must remain parked hidden");
}

#[test]
fn tower_30_razorfly_wall_bump_does_not_fly_out_of_bounds_and_mouse_steers_non_inverted() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_30").unwrap();
    let ai = Arc::new(Ai::read(&level).unwrap());
    let chars = Characters::read(&level).unwrap();
    let mut w = World::new(&level, ai.clone(), &chars);

    let rf = w.find("Mic_RazorFly").unwrap();
    for _ in 0..1800 {
        w.step(1.0 / 60.0);
        if w.razorfly_mode() == Some(r3_sim::RazorFlyMode::Flight) {
            break;
        }
    }
    assert_eq!(
        w.razorfly_mode(),
        Some(r3_sim::RazorFlyMode::Flight),
        "Mic_RazorFly must enter Flight mode after Tower_30 intro cutscenes"
    );

    // 1. Non-inverted mouse steering + Space (Jump) acceleration:
    // orient horizontally along +Y, steer mouse up (dy < 0) -> pitches UP (+Z),
    // steer mouse right (dx > 0) -> turns RIGHT (+X), hold Space (key 46 / pad 14) -> accelerates.
    w.actors[rf].face(glam::Vec3::Y);
    w.actors[rf].prev_transform = w.actors[rf].transform;
    assert!(w.steer_razorfly(0.0, -100.0, 1.0 / 60.0));
    assert!(
        w.actors[rf].sighting().z > 0.20,
        "Mouse up (dy < 0) must pitch Mic_RazorFly UP (non-inverted), got sighting={:.2?}",
        w.actors[rf].sighting()
    );
    w.actors[rf].face(glam::Vec3::Y);
    assert!(w.steer_razorfly(100.0, 0.0, 1.0 / 60.0));
    assert!(
        w.actors[rf].sighting().x > 0.20,
        "Mouse right (dx > 0) must turn Mic_RazorFly RIGHT, got sighting={:.2?}",
        w.actors[rf].sighting()
    );

    // 2. Fly straight into the -X tower wall holding Space (Jump):
    // must accelerate cleanly, bounce back gently off the wall with `Vector_33` impulse,
    // and stay strictly inside the tower (`-11.0 < x < 11.0`) instead of flying backwards
    // out of bounds at 60 u/s.
    w.actors[rf].face(glam::Vec3::NEG_X);
    w.actors[rf].prev_transform = w.actors[rf].transform;
    w.input.keys.insert(46);
    w.input.pad_buttons.insert(14);
    let mut peak_f26 = 0.0f32;
    let mut saw_bounce = false;
    let mut max_x = f32::NEG_INFINITY;
    for _ in 0..180 {
        w.steer_razorfly(0.0, 0.0, 1.0 / 60.0);
        w.step(1.0 / 60.0);
        let a = &w.actors[rf];
        let f26 = a.mind.as_ref().and_then(|m| m.vars.get(26)).map(|v| v.float()).unwrap_or(0.0);
        let v33 = a.mind.as_ref().and_then(|m| m.vars.get(33)).map(|v| v.vector()).unwrap_or(glam::Vec3::ZERO);
        peak_f26 = peak_f26.max(f26);
        if v33.x > 1.5 {
            saw_bounce = true;
        }
        max_x = max_x.max(a.position().x);
    }
    assert!(peak_f26 > 25.0, "Holding Space (Jump) must accelerate Mic_RazorFly (peak Float_26={peak_f26:.2})");
    assert!(saw_bounce, "Bumping the tower wall must apply a gentle outward Vector_33 bounce");
    assert!(
        max_x < 10.5,
        "Mic_RazorFly must not fly backwards out of bounds after bumping a wall (max_x={max_x:.2})"
    );
}

#[test]
fn tower_40_xowar_treadmill_and_reflux_lockjaw_shield_and_lightning() {
    let Some(dir) = data() else { return };
    let level = Level::load(&dir, "Tower_40").expect("load Tower_40");
    let chars = Characters::read(&level).expect("chars");
    let ai = Arc::new(Ai::read(&level).expect("ai"));
    let mut world = World::new(&level, ai, &chars);

    // 1. Xowar secret room: `YAM_mBestXowar_I1` must face `+X` along the 28-unit
    //    green treadmill belt (top face scrolling `-X`) and sit centered in Y.
    let xowar = world.find("YAM_mBestXowar_I1").expect("YAM_mBestXowar_I1");
    let xs = world.actors[xowar].sighting();
    let xp = world.actors[xowar].position();
    assert!(
        xs.x > 0.99 && xs.y.abs() < 0.05,
        "Xowar must run along +X opposite the -X treadmill belt, got sighting={xs:.2}"
    );
    assert!(
        (xp.y - -94.64).abs() < 0.5,
        "Xowar must stay centered on the treadmill belt Y=-94.64, got pos={xp:.2}"
    );

    // 2. Advance through Voyage -> Phase 1 Reflux arena.
    let ray = world.find("Rayman").expect("Rayman");
    let reflux = world.find("YAM_mRefluxTow40_I1").expect("Reflux");
    let blob = world.find("YAM_mRefBlob_I2").expect("RefBlob");
    for _ in 0..600 {
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
        if world.describe(ray).contains("rule[7]") {
            break;
        }
    }
    let wp_pos = world
        .waypoints
        .get(&r3_data::level::memory::Ptr { file: r3_data::level::memory::FileId::Lvl, offset: 0x37b848 })
        .expect("arena teleport waypoint")
        .position;
    world.actors[ray].set_position(wp_pos);
    for _ in 0..1200 {
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
        if world.describe(reflux).contains("rule[1]") && world.describe(blob).contains("rule[3]") {
            break;
        }
    }
    assert!(world.describe(reflux).contains("rule[1]"), "Reflux must enter Phase 1 rule[1]");
    assert!(world.describe(blob).contains("rule[3]"), "Reflux shield must be active in rule[3]");

    // 3. Observe Reflux's Phase 1 lightning attacks (sky strikes 10031, corona 10035, rings).
    world.cheats.god_mode = true;
    let mut saw_sky_bolt = false;
    let mut saw_corona = false;
    let mut saw_ring = false;
    for _ in 0..240 {
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
        if world.effects.beams.iter().any(|b| b.kind == 10031) {
            saw_sky_bolt = true;
        }
        if world.effects.beams.iter().any(|b| b.kind == 10035) {
            saw_corona = true;
        }
        if !world.effects.lightning_rings.is_empty() {
            saw_ring = true;
        }
    }
    assert!(saw_sky_bolt, "Reflux Phase 1 sky lightning strike (10031) must emit a 3D lightning beam");
    assert!(saw_corona, "Reflux scepter/crystal must emit 3D electric corona arcs (10035)");
    assert!(saw_ring, "Reflux lightning must emit 3D electric shockwave/telegraph rings");

    // 4. Grab LockJaw (`OLI_GrapCan_Phase1_2`), lock onto `YAM_mRefBlob_I2` from 22u,
    //    and HOLD Shoot continuously: must latch, emit 10998 LockJaw lightning, shatter
    //    the shield (`Int_11: 18 -> 0`), and open Reflux into vulnerable `rule[4]`.
    let grap_pos = world.actors[world.find("OLI_GrapCan_Phase1_2").expect("LockJaw can")].position();
    world.actors[ray].set_position(grap_pos);
    for _ in 0..90 {
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
    }
    let rpos = world.actors[reflux].position();
    let stand = rpos + glam::Vec3::new(-22.0, 0.0, 0.2);
    let face = (rpos - stand).normalize();
    let y = -glam::Vec3::new(face.x, face.y, 0.0).normalize();
    let x = y.cross(glam::Vec3::Z).normalize();
    let mut mat = glam::Mat4::from_mat3(glam::Mat3::from_cols(x, y, glam::Vec3::Z));
    mat.w_axis = stand.extend(1.0);
    world.actors[ray].transform = mat;
    world.sync_camera(stand - face * 6.0 + glam::Vec3::Z * 2.5, face);

    let mut saw_lockjaw_bolt = false;
    let mut saw_crawler = false;
    let mut shield_dropped = false;
    for t in 0..420 {
        world.input = Default::default();
        world.input.pad_buttons.insert(17); // Strafe / Lock-on
        if t == 10 || t >= 22 {
            // Tap Shoot at t=10 (and release) to throw LockJaw, then HOLD Shoot
            // continuously from t=22 onward to electrocute the shield!
            world.input.pad_buttons.insert(15);
        }
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
        if world.effects.beams.iter().any(|b| b.kind == 10998) {
            saw_lockjaw_bolt = true;
        }
        if world.actors.iter().any(|a| a.active && !a.template && a.model.as_deref() == Some("YAM_mRefluxProj")) {
            saw_crawler = true;
        }
        if world.describe(reflux).contains("rule[4]") {
            shield_dropped = true;
            break;
        }
    }
    assert!(saw_lockjaw_bolt, "LockJaw latching onto Reflux shield must immediately emit 10998 electric lightning");
    assert!(saw_crawler, "Reflux rule[12] must launch ground lightning crawlers while Rayman wears LockJaw");
    assert!(
        shield_dropped,
        "Holding LockJaw at 22u must shatter Reflux's shield and open rule[4] (Reflux={}, Blob={}, Int_11={:?})",
        world.describe(reflux),
        world.describe(blob),
        world.actors[blob].mind.as_ref().map(|m| &m.vars[11]),
    );

    // 5. Grab Heavy Metal Fist (`OLI_PowerCan_Phase1_1`) and punch vulnerable Reflux
    //    with One-Hit Kill ON: must immediately transition to Phase 2 (`rule[6]`).
    world.cheats.one_hit_kill = true;
    let pwr_pos = world.actors[world.find("OLI_PowerCan_Phase1_1").expect("HMF can")].position();
    world.actors[ray].set_position(pwr_pos);
    world.input = Default::default();
    for _ in 0..25 {
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
    }
    let punch_pos = rpos + glam::Vec3::new(-12.0, 0.0, 0.2);
    mat.w_axis = punch_pos.extend(1.0);
    world.actors[ray].transform = mat;
    world.sync_camera(punch_pos - face * 6.0 + glam::Vec3::Z * 2.5, face);
    let mut phase1_cleared = false;
    for t in 0..120 {
        world.input = Default::default();
        world.input.pad_buttons.insert(17);
        if t == 10 || t == 40 {
            world.input.pad_buttons.insert(15);
        }
        world.set_sound_playback_status(false, false);
        world.step(1.0 / 60.0);
        if world.describe(reflux).contains("rule[6]") {
            phase1_cleared = true;
            break;
        }
    }
    assert!(phase1_cleared, "Heavy Metal Fist punch on vulnerable Reflux must damage and clear Phase 1 (Reflux={})", world.describe(reflux));
}

#[test]
fn quicksave_full_state_roundtrip_and_eligibility_guards() {
    let Some(dir) = data() else { return };

    // 1. `wood_10`: grounded Rayman is allowed to quicksave, while cutscenes,
    //    mid-air, swimming, and non-Rayman/waterfall/vehicle states are blocked.
    let level = Level::load(&dir, "wood_10").expect("load wood_10");
    let ai = std::sync::Arc::new(Ai::read(&level).expect("ai"));
    let chars = Characters::read(&level).expect("chars");
    let mut w = World::new(&level, ai.clone(), &chars);
    // During the initial wood_10 intro cutscene / scripted walk-in, quicksave must be blocked.
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    assert!(
        w.quicksave_block_reason("wood_10").is_some(),
        "quicksave must be blocked during wood_10 intro cutscene / entry walk"
    );
    // Wait for intro cutscene & entry walk to hand control back to grounded Rayman.
    for _ in 0..1200 {
        w.step(1.0 / 60.0);
        if !w.cinemascope && w.cine.active_names().is_empty() && w.quicksave_block_reason("wood_10").is_none() {
            break;
        }
    }
    let ray = w.main_actor.expect("Rayman");
    assert_eq!(
        w.quicksave_block_reason("wood_10"),
        None,
        "grounded Rayman in wood_10 must be allowed to quicksave (state={})",
        w.describe(ray)
    );

    // Cutscene block check.
    w.cinemascope = true;
    assert!(
        w.quicksave_block_reason("wood_10").is_some_and(|r| r.contains("cutscene")),
        "quicksave must be blocked during cutscenes"
    );
    w.cinemascope = false;

    // Mid-air block check.
    let saved_ground = w.actors[ray].motion.report.ground;
    w.actors[ray].motion.on_ground = false;
    w.actors[ray].motion.report.ground = None;
    assert!(
        w.quicksave_block_reason("wood_10").is_some_and(|r| r.contains("mid-air")),
        "quicksave must be blocked in mid-air"
    );
    w.actors[ray].motion.on_ground = true;
    w.actors[ray].motion.report.ground = saved_ground;

    // Capture full-state quicksave snapshot.
    let snap_pos = w.actors[ray].position();
    let snap_hp = w.actors[ray].hit_points;
    let snap_time = w.clock.time_ms;
    let snap_frame = w.clock.frame;
    let snap_actor_count = w.actors.len();
    let snap_spos: Vec<(glam::Mat4, u32)> = w.spos.iter().map(|s| (s.world, s.flags)).collect();
    let bytes = w.capture_quicksave_bytes();
    assert!(bytes.len() > 4096, "full-state wood_10 snapshot should contain complete world state");

    // Mutate the world significantly (move Rayman, lower HP, move an SPO, fire a fist so
    // `GenerateObject` appends new always-pool actors growing `w.actors.len()`, advance 60 ticks).
    w.actors[ray].set_position(snap_pos + glam::Vec3::new(15.0, -10.0, 2.0));
    w.actors[ray].hit_points = 3;
    if let Some(spo) = w.spos.first_mut() {
        spo.world.w_axis.z += 5.0;
    }
    let shoot_key = w.controls.key_for("Key_Tirer").expect("Key_Tirer");
    for t in 0..60 {
        if (2..10).contains(&t) {
            w.input.keys.insert(shoot_key);
            w.input.pad_buttons.insert(15);
        } else {
            w.input.keys.remove(&shoot_key);
            w.input.pad_buttons.remove(&15);
        }
        w.step(1.0 / 60.0);
    }
    assert!(w.clock.frame > snap_frame + 50);

    // Restore in-place AND restore onto a brand-new `World` of the same level.
    w.restore_quicksave_bytes(&bytes).expect("in-place restore succeeds");
    assert!(w.actors[ray].position().distance(snap_pos) < 1e-5, "Rayman position must restore bit-exact");
    assert_eq!(w.actors[ray].hit_points, snap_hp);
    assert_eq!(w.clock.time_ms, snap_time);
    assert_eq!(w.clock.frame, snap_frame);
    assert_eq!(w.actors.len(), snap_actor_count);
    for (i, &(mat, flags)) in snap_spos.iter().enumerate() {
        assert_eq!(w.spos[i].world, mat);
        assert_eq!(w.spos[i].flags, flags);
    }
    // Verify simulation continues cleanly for 60 ticks after restore.
    for _ in 0..60 {
        w.step(1.0 / 60.0);
    }
    assert!(w.actors[ray].position().is_finite());

    let mut fresh = World::new(&level, ai, &chars);
    fresh.restore_quicksave_bytes(&bytes).expect("fresh-world restore succeeds");
    assert!(fresh.actors[ray].position().distance(snap_pos) < 1e-5);
    assert_eq!(fresh.clock.time_ms, snap_time);
    assert_eq!(fresh.clock.frame, snap_frame);
    for _ in 0..30 {
        fresh.step(1.0 / 60.0);
    }
    assert!(fresh.actors[ray].position().is_finite());

    // 2. Vehicle / boat (`sea_10`) and waterfall (`wood_11` `Mic_mGlobWaterfall`) must be blocked.
    let sea_lvl = Level::load(&dir, "sea_10").expect("load sea_10");
    let sea_ai = std::sync::Arc::new(Ai::read(&sea_lvl).expect("sea_10 ai"));
    let sea_chars = Characters::read(&sea_lvl).expect("sea_10 chars");
    let sea_w = World::new(&sea_lvl, sea_ai, &sea_chars);
    assert!(
        sea_w.quicksave_block_reason("sea_10").is_some(),
        "boat vehicle level sea_10 must block quicksave"
    );

    let w11_lvl = Level::load(&dir, "wood_11").expect("load wood_11");
    let w11_ai = std::sync::Arc::new(Ai::read(&w11_lvl).expect("wood_11 ai"));
    let w11_chars = Characters::read(&w11_lvl).expect("wood_11 chars");
    let mut w11 = World::new(&w11_lvl, w11_ai, &w11_chars);
    w11.cinemascope = false;
    w11.cine.active_names();
    if let Some(wf) = w11
        .actors
        .iter()
        .position(|a| a.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("Mic_mGlobWaterfall")))
    {
        w11.main_actor = Some(wf);
        assert!(
            w11.quicksave_block_reason("wood_11").is_some_and(|r| r.contains("waterfall")),
            "swimming up the waterfall (`Mic_mGlobWaterfall`) must block quicksave"
        );
    }
}








