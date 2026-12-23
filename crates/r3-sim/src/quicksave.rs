//! Full-state in-level quicksave & quickload (`F5` / `F9`).
//!
//! Captures a bit-exact binary snapshot of the live [`World`] — every actor
//! (placed and dynamically generated pool objects), mind variables, suspended
//! waits, animations, moving level `SPO`s, waypoints/graphs, `CheapList`
//! pickups, camera controller, active music/ambiance, texture overrides, and
//! campaign [`SaveState`] — so loading resumes from the exact saved spot.
//!
//! Quicksaving is intentionally guarded by [`World::quicksave_block_reason`] to
//! disallow unsafe or scripted contexts: cutscenes, vehicles, swimming up the
//! waterfall, special gameplay transformations, Shock Rocket flight, mid-air /
//! climbing / hanging / swimming / sliding / hurt states, and hazardous ground.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat3, Mat4, Vec3};
use r3_data::level::collision::flags as surface;
use r3_data::level::memory::{FileId, Ptr};

use crate::camera::CameraParams;
use crate::cheap::{CheapAura, CheapCharacter, CheapList};
use crate::collider::Collider;
use crate::dynamics::{CollisionReport, MechanicsOverride, Motion, Request, Touch, mech};
use crate::effects::{CineComboHud, HudSprite};
use crate::game_flow::{HudText, SaveState, TextAlign};
use crate::interp::{Wait, WaitKind};
use crate::subanim::SubAnim;
use crate::value::Value;
use crate::world::{
    custom_bits, Actor, BlendFrom, ChannelOverride, InternalLight, MindState, Start, Way,
    Waypoint, World,
};

const MAGIC: &[u8; 4] = b"R3W1";
const FORMAT_VERSION: u32 = 1;
const MAX_COLLECTION: usize = 1 << 20;

/// Models representing vehicle or special-gameplay control where quicksave is disabled.
const SPECIAL_VEHICLE_MODELS: &[&str] = &[
    "Mic_mRailsurf",
    "Mic_mSnowSurf",
    "Mic_mRayKart",
    "Mic_mBadKart",
    "Mic_mFabShuttle",
    "Mic_mRazorFly",
    "NIN_m_SpaceFight",
    "LAU_mMastercagSnipe",
];

impl World {
    /// Returns `None` when the player is safely grounded on foot and allowed to
    /// quicksave (`F5`), or `Some(reason)` explaining why quicksave is currently
    /// unavailable (cutscene, vehicle, waterfall, special gameplay, mid-air, etc.).
    pub fn quicksave_block_reason(&self, level_name: &str) -> Option<&'static str> {
        let lower = level_name.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "staff" | "endgame" | "menu" | "menu_00") {
            return Some("Quicksave is not available here");
        }
        if self.game_flow.pending_map.is_some()
            || self.game_flow.reload_requested
            || self.game_flow.menu_request.is_some()
            || self.game_flow.play_video_now
            || self.game_flow.play_video_after_level
        {
            return Some("Quicksave is not available right now");
        }
        if !self.cine.active.is_empty() || self.cinemascope || self.is_cutscene_skippable() {
            return Some("Quicksave is not available during cutscenes");
        }
        if self.engine_frozen_by.is_some() {
            return Some("Quicksave is not available right now");
        }
        if self.is_boat_level() || self.razorfly_mode().is_some() {
            return Some("Quicksave is not available during vehicle sections");
        }
        if self.shock_rocket_actor().is_some() {
            return Some("Quicksave is not available while guiding a Shock Rocket");
        }
        // LockJaw grapple chain actively latched onto an enemy (`YAM_Poing.rule[8]`).
        let lockjaw_latched = self.actors.iter().any(|a| {
            a.active
                && !a.template
                && a.model.as_deref() == Some("YAM_Poing")
                && a.mind
                    .as_ref()
                    .and_then(|m| m.rule)
                    .and_then(|r| self.ai.behavior_ref(r))
                    .is_some_and(|b| !b.reflex && b.index == 8)
        });
        if lockjaw_latched {
            return Some("Quicksave is not available while grappling");
        }

        let Some(main_id) = self.main_actor else {
            return Some("Quicksave is not available right now");
        };
        let actor = &self.actors[main_id];
        let is_rayman = actor.name.eq_ignore_ascii_case("Rayman")
            || actor.family.as_deref().is_some_and(|f| f.eq_ignore_ascii_case("Rayman"));
        if !is_rayman {
            if let Some(model) = actor.model.as_deref() {
                if model.eq_ignore_ascii_case("Mic_mGlobWaterfall") {
                    return Some("Quicksave is not available while swimming up the waterfall");
                }
                if SPECIAL_VEHICLE_MODELS.iter().any(|m| model.eq_ignore_ascii_case(m)) {
                    return Some("Quicksave is not available during vehicle sections");
                }
            }
            return Some("Quicksave is not available during special gameplay");
        }

        // Catch hidden/locked Rayman riding a special/vehicle actor (e.g. waterfall,
        // Teensie Highway, snowboard, Shoe Kart, toad, Stomper).
        let blocked_bits = custom_bits::NO_AI | custom_bits::NO_MECHANICS | custom_bits::IN_CINE;
        if !actor.visible() || (actor.custom_bits & blocked_bits) != 0 || self.is_externally_input_locked(actor) {
            for other in &self.actors {
                if !other.active || other.template || !other.visible() {
                    continue;
                }
                if let Some(m) = other.model.as_deref() {
                    if m.eq_ignore_ascii_case("Mic_mGlobWaterfall") {
                        return Some("Quicksave is not available while swimming up the waterfall");
                    }
                    if SPECIAL_VEHICLE_MODELS.iter().any(|vm| m.eq_ignore_ascii_case(vm)) {
                        return Some("Quicksave is not available during vehicle sections");
                    }
                    if m.eq_ignore_ascii_case("SET_mRaymanToad") {
                        return Some("Quicksave is not available during special gameplay");
                    }
                }
            }
            return Some("Quicksave is not available during cutscenes");
        }
        if self.is_camera_scripted() && !self.is_boss_camera_active() {
            return Some("Quicksave is not available during cutscenes");
        }
        if actor.hit_points <= 0 {
            return Some("Quicksave is not available right now");
        }

        // Check `YLT_RaymanModel` active rule for airborne, climbing, swimming,
        // sliding, grappling, hurt/death, or scripted entry-walk states.
        if actor.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("YLT_RaymanModel")) {
            if let Some(rule_idx) = actor
                .mind
                .as_ref()
                .and_then(|m| m.rule)
                .and_then(|r| self.ai.behavior_ref(r))
                .filter(|b| !b.reflex)
                .map(|b| b.index)
            {
                match rule_idx {
                    0 | 61..=67 => return Some("Quicksave is not available during cutscenes"),
                    2 | 3 | 4 | 7 | 8 | 17 | 18 => return Some("Cannot quicksave in mid-air"),
                    6 => return Some("Quicksave is not available while grappling"),
                    9..=13 => return Some("Quicksave is not available while taking damage"),
                    19..=24 | 28 | 31 | 32 | 39 | 48 | 69 => {
                        return Some("Cannot quicksave while climbing or hanging");
                    }
                    29 => return Some("Cannot quicksave while sliding"),
                    49 | 54 | 55 => return Some("Cannot quicksave while swimming"),
                    _ => {}
                }
            }
        }

        if self.is_player_helicoptering() {
            return Some("Cannot quicksave in mid-air");
        }

        // Active mechanics flags (state card merged with per-state overrides).
        let state_flags = actor
            .state
            .and_then(|s| self.states.get(&s))
            .and_then(|info| info.mechanics.as_ref())
            .map_or(0, |m| m.flags);
        let eff_flags = (state_flags | actor.motion.overrides.on) & !actor.motion.overrides.off;
        if (eff_flags & mech::SWIM) != 0 || actor.motion.report.water.is_some() {
            return Some("Cannot quicksave while swimming");
        }
        if (eff_flags & (mech::CLIMBING | mech::GYMNASTICS)) != 0 {
            return Some("Cannot quicksave while climbing or hanging");
        }

        // Must be firmly grounded on safe, non-sliding solid footing.
        let Some(ground) = actor.motion.report.ground else {
            return Some("Cannot quicksave in mid-air");
        };
        if !actor.motion.on_ground || actor.speed.z.abs() > 2.0 {
            return Some("Cannot quicksave in mid-air");
        }
        if (ground.flags & surface::SLIDE) != 0 || ground.normal.z < 0.72 {
            return Some("Cannot quicksave while sliding");
        }
        let hazard = surface::TRAMPOLINE
            | surface::ELECTRIC
            | surface::LAVA_DEATH
            | surface::FALL_TRIGGER
            | surface::HURT_TRIGGER
            | surface::DEATH
            | surface::WATER;
        if (ground.flags & hazard) != 0 {
            return Some("Cannot quicksave on hazardous ground");
        }

        None
    }

    /// Captures a complete, bit-exact binary snapshot of the entire live level
    /// simulation so it can be written to disk and restored later (`F5` / `F9`).
    pub fn capture_quicksave_bytes(&mut self) -> Vec<u8> {
        self.sync_live_progress_to_save();
        let mut w = Writer::new();
        w.bytes(MAGIC);
        w.u32(FORMAT_VERSION);

        // Level structural counts for strict compatibility validation on restore.
        w.u32(self.initial_actor_count as u32);
        w.u32(self.actors.len() as u32);
        w.u32(self.spos.len() as u32);

        // 1. All actors (placed + templates + dynamically generated pool copies).
        for (idx, a) in self.actors.iter().enumerate() {
            let template_idx = if idx >= self.initial_actor_count {
                self.actors[..self.initial_actor_count]
                    .iter()
                    .position(|t| t.template && t.node == a.node)
                    .or_else(|| {
                        self.actors[..self.initial_actor_count]
                            .iter()
                            .position(|t| t.template && t.model == a.model && t.family == a.family)
                    })
            } else {
                None
            };
            w.opt_u32(template_idx.map(|i| i as u32));
            w.u32(a.node as u32);
            w.ptr(a.data);
            w.mat4(a.transform);
            w.mat4(a.prev_transform);
            w.vec3(a.speed);
            w.vec3(a.scale);
            w.opt_ptr(a.state);
            w.f32(a.frame);
            w.u32(a.sub_anims.len() as u32);
            for sa in &a.sub_anims {
                w.u32(sa.index);
                w.f32(sa.frame);
                w.f32(sa.elapsed);
                w.f32(sa.start_frame);
                w.bool(sa.once);
                w.f32(sa.smooth);
                w.bool(sa.a);
                w.u32(sa.bits);
                w.u32(sa.cycle);
            }
            w.bool(a.blend.is_some());
            if let Some(b) = a.blend {
                w.u16(b.animation);
                w.f32(b.frame);
                w.f32(b.frames);
                w.f32(b.speed);
                w.f32(b.elapsed);
            }
            w.bool(a.action_ended);
            w.u8(a.ended_state_custom_bits);
            w.u32(a.user_events);
            for ch in a.user_event_channels {
                w.i16(ch);
            }
            w.i32(a.action_return);
            w.f32(a.anim_rate);
            w.bool(a.anim_frozen);
            w.opt_ptr(a.action_root);
            w.u32(a.anim_cycle);
            w.u64(a.custom_bits);
            w.u32(a.custom.len() as u32);
            for (&(k0, k1), val) in &a.custom {
                w.u8(k0);
                w.i32(k1);
                w.value(val);
            }
            w.i32(a.hit_points);
            w.i32(a.hit_points_max);
            w.i32(a.hit_points_limit);
            w.i32(a.hit_points_init.0);
            w.i32(a.hit_points_init.1);
            w.u32(a.hidden_channels.len() as u32);
            for &ch in &a.hidden_channels {
                w.i16(ch);
            }
            w.u32(a.channel_overrides.len() as u32);
            for (&ch, ov) in &a.channel_overrides {
                w.i16(ch);
                w.opt_vec3(ov.world_position);
                w.vec3(ov.local_offset);
                w.opt_mat3(ov.world_rotation);
                w.mat3(ov.extra_rotation);
                w.opt_vec3(ov.scale);
                w.bool(ov.propagate);
            }
            w.opt_ptr(a.object_table);
            w.u32(a.object_swaps.len() as u32);
            for &(s0, s1) in &a.object_swaps {
                w.u16(s0);
                w.u16(s1);
            }
            w.opt_ptr(a.skin_material);
            w.u32(a.spo_flags);
            w.i32(a.internal_light.mode);
            w.vec3(a.internal_light.ambient);
            w.vec3(a.internal_light.direction);
            w.vec3(a.internal_light.color);
            w.bool(a.collider.is_some());
            if let Some(c) = a.collider {
                w.bool(c.hit);
                w.i32(c.priority);
                w.i32(c.kind);
                for r in c.reals {
                    w.f32(r);
                }
                for v in c.vectors {
                    w.vec3(v);
                }
                for act in c.actors {
                    w.opt_u32(act.map(|x| x as u32));
                }
            }
            w.opt_ptr(a.way.graph);
            w.u32(a.way.capabilities);
            w.u32(a.way.path.len() as u32);
            for &p in &a.way.path {
                w.ptr(p);
            }
            w.i32(a.way.index);
            w.bool(a.way.circular);
            w.f32(a.too_far);
            w.bool(a.always_active);
            w.bool(a.zones.is_some());
            if let Some(z) = &a.zones {
                for k in 0..4 {
                    w.u32(z.on[k].len() as u32);
                    for &id in &z.on[k] {
                        w.u16(id);
                    }
                    w.u32(z.forced[k]);
                }
                w.u32(z.zde_overrides.len() as u32);
                for &ov in &z.zde_overrides {
                    w.opt_vec3(ov);
                }
            }
            w.i32(a.traction_factor);
            w.bool(a.show_shadow);
            w.bool(a.no_collision_with_projectile);
            w.bool(a.no_collision_with_second_charact);
            w.opt_u32(a.last_collision_actor.map(|x| x as u32));
            w.opt_u32(a.frame_collision_actor.map(|x| x as u32));
            w.bool(a.last_collision_point.is_some());
            if let Some((p, n)) = a.last_collision_point {
                w.vec3(p);
                w.vec3(n);
            }
            w.bool(a.frame_collision_point.is_some());
            if let Some((p, n)) = a.frame_collision_point {
                w.vec3(p);
                w.vec3(n);
            }
            w.opt_u32(a.father.map(|x| x as u32));
            w.i32(a.platform_type);
            w.bool(a.hier_control_link);
            w.bool(a.active);
            w.bool(a.template);
            w.opt_u32(a.slot.map(|x| x as u32));
            w.opt_u32(a.generated_by.map(|x| x as u32));
            w.bool(a.mind.is_some());
            if let Some(m) = &a.mind {
                w.ptr(m.model);
                w.opt_ptr(m.rule);
                w.opt_ptr(m.reflex);
                w.opt_ptr(m.prev_rule);
                w.opt_ptr(m.prev_reflex);
                w.opt_ptr(m.start.0);
                w.opt_ptr(m.start.1);
                w.u32(m.vars.len() as u32);
                for v in &m.vars {
                    w.value(v);
                }
                w.u32(m.initial.len() as u32);
                for v in &m.initial {
                    w.value(v);
                }
                w.opt_wait(&m.rule_wait);
                w.opt_wait(&m.reflex_wait);
                w.u32(m.switches);
                w.u32(m.changes[0]);
                w.u32(m.changes[1]);
                w.u16(m.turns);
            }
            w.motion(&a.motion);
            w.bool(a.position_fixed);
            w.bool(a.spo_carried_this_tick);
            w.u64(a.last_handled_frame);
            w.u16(a.brain_freq);
            w.u16(a.brain_tick);
            w.opt_u32(a.current_sector.map(|x| x as u32));
            w.bool(a.last_collider_from_player);
            w.bool(a.reinit_on_kill);
            w.opt_ptr(a.start.state);
            w.u64(a.start.custom_bits);
            w.mat4(a.start.transform);
            w.u32(a.start.spo_flags);
        }

        // 2. Dynamic SPOs (doors, lifts, moving platforms, breakable panels).
        for spo in &self.spos {
            w.ptr(spo.at);
            w.mat4(spo.world);
            w.u32(spo.flags);
        }

        // 3. Mutable waypoints & waypoint-graph node kinds / arc weights.
        w.u32(self.waypoints.len() as u32);
        for (&p, wp) in &self.waypoints {
            w.ptr(p);
            w.vec3(wp.position);
            w.f32(wp.radius);
            w.opt_ptr(wp.parent);
        }
        w.u32(self.graphs.len() as u32);
        for (&p, g) in &self.graphs {
            w.ptr(p);
            w.u32(g.nodes.len() as u32);
            for node in &g.nodes {
                w.u32(node.kind);
                w.u32(node.arcs.len() as u32);
                for arc in &node.arcs {
                    w.u32(arc.capabilities);
                    w.i32(arc.weight);
                }
            }
        }

        // 4. Core world clock, player pointer, RNG, input blocks, sectors.
        w.opt_u32(self.main_actor.map(|x| x as u32));
        w.opt_u32(self.pending_main_actor.map(|x| x as u32));
        w.u32(self.clock.time_ms);
        w.u32(self.clock.delta_ms);
        w.u64(self.clock.frame);
        w.f64(self.clock.seconds);
        w.u64(self.rng);
        w.bool(self.cinemascope);
        w.u32(self.disabled_buttons.len() as u32);
        for &p in &self.disabled_buttons {
            w.ptr(p);
        }
        w.bool(self.fog_active);
        w.opt_u32(self.engine_frozen_by.map(|x| x as u32));
        w.opt_u32(self.current_sector.map(|x| x as u32));
        w.u32(self.active_sectors.len() as u32);
        for &s in &self.active_sectors {
            w.u32(s as u32);
        }
        w.u32(self.sk8_fails);
        w.bool(self.sk8_skip_prompt_pending);
        w.bool(self.prev_sk8_wipeout);
        w.bool(self.sk8_wait_respawn);
        w.bool(self.shock_rocket_boost_armed);
        w.f32(self.ladder_mantle_assist);
        w.vec3(self.ladder_mantle_dir);
        w.f32(self.ladder_mantle_ledge_z);

        // 5. Camera controller (`StdCamer`).
        w.camera_params(&self.camera.layers[0]);
        w.camera_params(&self.camera.layers[1]);
        w.i32(self.camera.saved_constants_id);
        w.vec3(self.camera.position);
        w.vec3(self.camera.target);
        w.i32(self.camera.mode);
        w.i32(self.camera.constants_id);
        w.bool(self.camera.forced_position_active);
        w.bool(self.camera.forced_target_active);
        w.bool(self.camera.forced_ref_axis_active);
        w.bool(self.camera.layer1_dirty);
        w.bool(self.camera.updated);

        // 6. Sound state (tracks, ambiance, volumes, semaphores, saved themes).
        for v in self.sound.volumes {
            w.i32(v);
        }
        for p in self.sound.paused {
            w.bool(p);
        }
        w.bool(self.sound.stereo);
        w.bool(self.sound.doppler);
        w.bool(self.sound.micro_active);
        w.f32(self.sound.rolloff.0);
        w.f32(self.sound.rolloff.1);
        w.f32(self.sound.prev_music_fade_out);
        w.opt_u32(self.sound.current_music);
        w.opt_u32(self.sound.current_ambiance);
        w.u32(self.sound.saved_themes.len() as u32);
        for &(m, a) in &self.sound.saved_themes {
            w.opt_u32(m);
            w.opt_u32(a);
        }
        w.u32(self.sound.event_slots.len() as u32);
        for (&k, &v) in &self.sound.event_slots {
            w.i32(k);
            w.u32(v);
        }
        w.u32(self.sound.semaphores.len() as u32);
        for (&k, &v) in &self.sound.semaphores {
            w.i32(k);
            w.i32(v);
        }
        w.opt_u32(self.sound.mecha_actor.map(|x| x as u32));
        w.i32(self.sound.last_handle);
        w.i32(self.sound.next_handle);
        w.bool(self.sound.music_marker_active);
        w.bool(self.sound.music_marker_explicit);
        w.f32(self.sound.music_marker_timer);
        w.f32(self.sound.music_marker_period);
        w.u32(self.sound.music_marker_beat);

        // 7. Game flow, persistent SaveState, and active JffTxt HUD strings.
        w.save_state(&self.game_flow.save);
        w.i32(self.game_flow.revisit_env);
        w.u32(self.game_flow.texts.len() as u32);
        for (&slot, t) in &self.game_flow.texts {
            w.i32(slot);
            w.f32(t.pos[0]);
            w.f32(t.pos[1]);
            w.f32(t.size);
            w.str(&t.text);
            w.u8(match t.align {
                TextAlign::Left => 0,
                TextAlign::Center => 1,
                TextAlign::Right => 2,
            });
            w.f32(t.alpha);
            w.bytes(&t.color);
            w.f32(t.ttl);
        }
        w.u32(self.game_flow.text_colors.len() as u32);
        for (&slot, c) in &self.game_flow.text_colors {
            w.i32(slot);
            w.bytes(c);
        }
        w.bytes(&self.game_flow.default_text_color);
        w.u32(self.game_flow.fade_targets.len() as u32);
        for (&slot, &tgt) in &self.game_flow.fade_targets {
            w.i32(slot);
            w.f32(tgt);
        }

        // 8. Cheap character pickup lists (gems, lums, rings).
        w.u32(self.cheap_lists.len() as u32);
        for list in &self.cheap_lists {
            w.u32(list.owner as u32);
            w.u32(list.capacity as u32);
            w.u32(list.items.len() as u32);
            for item in &list.items {
                w.vec3(item.position);
                w.vec3(item.direction);
                w.bool(item.active);
                w.opt_u32(item.deactivated_at);
            }
            w.f32(list.min_dist_sq);
            w.f32(list.max_dist_sq);
            w.u32(list.timer_ms);
            w.u8(list.mode);
            w.u32(list.options);
            w.u32(list.closest as u32);
            w.u32(list.furthest as u32);
            w.u32(list.reactivated as u32);
            w.bool(list.aura.is_some());
            if let Some(a) = list.aura {
                w.opt_ptr(a.material);
                w.vec3(a.size);
                w.f32(a.alpha);
                w.f32(a.alpha_wobble);
            }
        }

        // 9. Material overrides, cutscene counters & reference anchors.
        w.u32(self.texture_offsets.len() as u32);
        for (&p, &[u, v]) in &self.texture_offsets {
            w.ptr(p);
            w.f32(u);
            w.f32(v);
        }
        w.u32(self.material_skins.len() as u32);
        for (&p, &skin) in &self.material_skins {
            w.ptr(p);
            w.u32(skin as u32);
        }
        w.u32(self.material_scrolling.len() as u32);
        for (&p, &on) in &self.material_scrolling {
            w.ptr(p);
            w.bool(on);
        }
        w.u32(self.cine_events.len() as u32);
        for (k, &v) in &self.cine_events {
            w.str(k);
            w.i32(v);
        }
        w.u32(self.cine.last_ref.len() as u32);
        for (&a, &(m, pos)) in &self.cine.last_ref {
            w.u32(a as u32);
            w.mat4(m);
            w.vec3(pos);
        }

        // 10. Persistent HUD / effect state.
        w.f32(self.effects.arcane_dissolve_stage);
        w.f32(self.effects.elapsed);
        w.u32(self.effects.hud_sprites.len() as u32);
        for hs in &self.effects.hud_sprites {
            w.i32(hs.handle);
            w.i32(hs.slot);
            w.f32(hs.min_pct[0]);
            w.f32(hs.min_pct[1]);
            w.f32(hs.max_pct[0]);
            w.f32(hs.max_pct[1]);
            w.f32(hs.alpha);
            w.opt_ptr(hs.material);
            w.f32(hs.ttl);
        }
        w.bool(self.effects.cine_combo_hud.is_some());
        if let Some(hud) = self.effects.cine_combo_hud {
            w.f32(hud.x_pct);
            w.f32(hud.y_pct);
            w.f32(hud.scale);
            w.f32(hud.score);
            w.f32(hud.combo_points);
            w.f32(hud.combo_fill);
            w.bool(hud.combo_active);
            w.f32(hud.flash);
            w.bool(hud.pulsing);
        }
        w.opt_f32(self.effects.bonus_gauge);
        w.f32(self.effects.screen_fade);
        w.f32(self.effects.screen_fade_target);
        w.f32(self.effects.screen_fade_speed);
        w.f32(self.effects.music_fx_strength);
        w.opt_ptr(self.effects.lockjaw_lightning_mat);
        w.opt_ptr(self.effects.lockjaw_spark_mat);
        w.i32(self.effects.last_handle);
        w.i32(self.effects.next_handle);

        w.buf
    }

    /// Restores a previously captured full-state quicksave snapshot onto a
    /// [`World`] of the same level (either live in-place or freshly loaded).
    pub fn restore_quicksave_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut r = Reader::new(bytes);
        let magic = r.fixed::<4>()?;
        if &magic != MAGIC {
            return Err("Invalid quicksave snapshot magic".to_owned());
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(format!("Unsupported quicksave snapshot version {version}"));
        }
        let base_count = r.u32()? as usize;
        let actor_count = r.u32()? as usize;
        let spo_count = r.u32()? as usize;
        if base_count != self.initial_actor_count {
            return Err(format!(
                "Quicksave actor table mismatch (saved {base_count}, level has {})",
                self.initial_actor_count
            ));
        }
        if actor_count < base_count || actor_count > MAX_COLLECTION {
            return Err("Corrupt quicksave actor count".to_owned());
        }
        if spo_count != self.spos.len() {
            return Err(format!(
                "Quicksave SPO count mismatch (saved {spo_count}, level has {})",
                self.spos.len()
            ));
        }

        // Restore into a cloned staging copy of base actors first so any parse
        // error leaves `self` untouched!
        let mut new_actors: Vec<Actor> = self.actors[..self.initial_actor_count].to_vec();
        new_actors.reserve(actor_count.saturating_sub(base_count));

        for idx in 0..actor_count {
            let template_idx = r.opt_u32()?.map(|x| x as usize);
            let node = r.u32()? as usize;
            let data = r.ptr()?;
            let mut actor = if idx < base_count {
                let a = new_actors[idx].clone();
                if a.node != node {
                    return Err(format!("Quicksave actor {idx} node mismatch (saved {node}, level {})", a.node));
                }
                a
            } else {
                let tpl = template_idx
                    .filter(|&t| t < base_count)
                    .or_else(|| new_actors[..base_count].iter().position(|t| t.template && t.node == node))
                    .ok_or_else(|| format!("Missing template for generated actor {idx} (node {node})"))?;
                new_actors[tpl].clone()
            };

            actor.data = data;
            actor.transform = r.mat4()?;
            actor.prev_transform = r.mat4()?;
            actor.speed = r.vec3()?;
            actor.scale = r.vec3()?;
            actor.state = r.opt_ptr()?;
            actor.frame = r.f32()?;
            actor.cine_anim = None;

            let sa_len = r.count()?;
            actor.sub_anims.clear();
            actor.sub_anims.reserve(sa_len);
            for _ in 0..sa_len {
                actor.sub_anims.push(SubAnim {
                    index: r.u32()?,
                    frame: r.f32()?,
                    elapsed: r.f32()?,
                    start_frame: r.f32()?,
                    once: r.bool()?,
                    smooth: r.f32()?,
                    a: r.bool()?,
                    bits: r.u32()?,
                    cycle: r.u32()?,
                });
            }
            actor.blend = if r.bool()? {
                Some(BlendFrom {
                    animation: r.u16()?,
                    frame: r.f32()?,
                    frames: r.f32()?,
                    speed: r.f32()?,
                    elapsed: r.f32()?,
                })
            } else {
                None
            };
            actor.action_ended = r.bool()?;
            actor.ended_state_custom_bits = r.u8()?;
            actor.user_events = r.u32()?;
            for ch in &mut actor.user_event_channels {
                *ch = r.i16()?;
            }
            actor.action_return = r.i32()?;
            actor.anim_rate = r.f32()?;
            actor.anim_frozen = r.bool()?;
            actor.action_root = r.opt_ptr()?;
            actor.anim_cycle = r.u32()?;
            actor.custom_bits = r.u64()?;
            let custom_len = r.count()?;
            actor.custom = HashMap::with_capacity(custom_len);
            for _ in 0..custom_len {
                let k0 = r.u8()?;
                let k1 = r.i32()?;
                let val = r.value()?;
                actor.custom.insert((k0, k1), val);
            }
            actor.hit_points = r.i32()?;
            actor.hit_points_max = r.i32()?;
            actor.hit_points_limit = r.i32()?;
            actor.hit_points_init = (r.i32()?, r.i32()?);
            let hc_len = r.count()?;
            actor.hidden_channels = HashSet::with_capacity(hc_len);
            for _ in 0..hc_len {
                actor.hidden_channels.insert(r.i16()?);
            }
            let ov_len = r.count()?;
            actor.channel_overrides = HashMap::with_capacity(ov_len);
            for _ in 0..ov_len {
                let ch = r.i16()?;
                let ov = ChannelOverride {
                    world_position: r.opt_vec3()?,
                    local_offset: r.vec3()?,
                    world_rotation: r.opt_mat3()?,
                    extra_rotation: r.mat3()?,
                    scale: r.opt_vec3()?,
                    propagate: r.bool()?,
                };
                actor.channel_overrides.insert(ch, ov);
            }
            actor.object_table = r.opt_ptr()?;
            let sw_len = r.count()?;
            actor.object_swaps = Vec::with_capacity(sw_len);
            for _ in 0..sw_len {
                actor.object_swaps.push((r.u16()?, r.u16()?));
            }
            actor.skin_material = r.opt_ptr()?;
            actor.spo_flags = r.u32()?;
            actor.internal_light = InternalLight {
                mode: r.i32()?,
                ambient: r.vec3()?,
                direction: r.vec3()?,
                color: r.vec3()?,
            };
            actor.collider = if r.bool()? {
                let hit = r.bool()?;
                let priority = r.i32()?;
                let kind = r.i32()?;
                let reals = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
                let vectors = [r.vec3()?, r.vec3()?, r.vec3()?, r.vec3()?];
                let actors = [
                    r.opt_u32()?.map(|x| x as usize),
                    r.opt_u32()?.map(|x| x as usize),
                    r.opt_u32()?.map(|x| x as usize),
                    r.opt_u32()?.map(|x| x as usize),
                ];
                Some(Collider { hit, priority, kind, reals, vectors, actors })
            } else {
                None
            };
            let way_graph = r.opt_ptr()?;
            let way_cap = r.u32()?;
            let way_len = r.count()?;
            let mut way_path = Vec::with_capacity(way_len);
            for _ in 0..way_len {
                way_path.push(r.ptr()?);
            }
            actor.way = Way {
                graph: way_graph,
                capabilities: way_cap,
                path: way_path,
                index: r.i32()?,
                circular: r.bool()?,
            };
            actor.too_far = r.f32()?;
            actor.always_active = r.bool()?;
            let has_zones = r.bool()?;
            if has_zones {
                let mut on: [Vec<u16>; 4] = Default::default();
                let mut forced = [0u32; 4];
                for k in 0..4 {
                    let n = r.count()?;
                    let mut list = Vec::with_capacity(n);
                    for _ in 0..n {
                        list.push(r.u16()?);
                    }
                    on[k] = list;
                    forced[k] = r.u32()?;
                }
                let zde_len = r.count()?;
                let mut zde_overrides = Vec::with_capacity(zde_len);
                for _ in 0..zde_len {
                    zde_overrides.push(r.opt_vec3()?);
                }
                if let Some(z) = actor.zones.as_mut() {
                    z.on = on;
                    z.forced = forced;
                    z.zde_overrides = zde_overrides;
                }
            }
            actor.traction_factor = r.i32()?;
            actor.show_shadow = r.bool()?;
            actor.no_collision_with_projectile = r.bool()?;
            actor.no_collision_with_second_charact = r.bool()?;
            actor.last_collision_actor = r.opt_u32()?.map(|x| x as usize);
            actor.frame_collision_actor = r.opt_u32()?.map(|x| x as usize);
            actor.last_collision_point = if r.bool()? { Some((r.vec3()?, r.vec3()?)) } else { None };
            actor.frame_collision_point = if r.bool()? { Some((r.vec3()?, r.vec3()?)) } else { None };
            actor.father = r.opt_u32()?.map(|x| x as usize);
            actor.platform_type = r.i32()?;
            actor.hier_control_link = r.bool()?;
            actor.active = r.bool()?;
            actor.template = r.bool()?;
            actor.slot = r.opt_u32()?.map(|x| x as usize);
            actor.generated_by = r.opt_u32()?.map(|x| x as usize);
            actor.mind = if r.bool()? {
                let model = r.ptr()?;
                let rule = r.opt_ptr()?;
                let reflex = r.opt_ptr()?;
                let prev_rule = r.opt_ptr()?;
                let prev_reflex = r.opt_ptr()?;
                let start = (r.opt_ptr()?, r.opt_ptr()?);
                let v_len = r.count()?;
                let mut vars = Vec::with_capacity(v_len);
                for _ in 0..v_len {
                    vars.push(r.value()?);
                }
                let i_len = r.count()?;
                let mut initial = Vec::with_capacity(i_len);
                for _ in 0..i_len {
                    initial.push(r.value()?);
                }
                let rule_wait = r.opt_wait()?;
                let reflex_wait = r.opt_wait()?;
                let switches = r.u32()?;
                let changes = [r.u32()?, r.u32()?];
                let turns = r.u16()?;
                Some(MindState {
                    model,
                    rule,
                    reflex,
                    prev_rule,
                    prev_reflex,
                    start,
                    vars,
                    initial,
                    rule_wait,
                    reflex_wait,
                    switches,
                    changes,
                    turns,
                })
            } else {
                None
            };
            actor.motion = r.motion()?;
            actor.position_fixed = r.bool()?;
            actor.spo_carried_this_tick = r.bool()?;
            actor.last_handled_frame = r.u64()?;
            actor.brain_freq = r.u16()?;
            actor.brain_tick = r.u16()?;
            actor.current_sector = r.opt_u32()?.map(|x| x as usize);
            actor.last_collider_from_player = r.bool()?;
            actor.reinit_on_kill = r.bool()?;
            actor.start = Start {
                state: r.opt_ptr()?,
                custom_bits: r.u64()?,
                transform: r.mat4()?,
                spo_flags: r.u32()?,
            };

            if idx < base_count {
                new_actors[idx] = actor;
            } else {
                new_actors.push(actor);
            }
        }

        // 2. SPOs.
        let mut new_spos = Vec::with_capacity(spo_count);
        for i in 0..spo_count {
            let at = r.ptr()?;
            if self.spos[i].at != at {
                return Err(format!("Quicksave SPO {i} pointer mismatch"));
            }
            new_spos.push((r.mat4()?, r.u32()?));
        }

        // 3. Waypoints & graphs.
        let wp_len = r.count()?;
        let mut new_wps = Vec::with_capacity(wp_len);
        for _ in 0..wp_len {
            let p = r.ptr()?;
            let wp = Waypoint {
                position: r.vec3()?,
                radius: r.f32()?,
                parent: r.opt_ptr()?,
            };
            new_wps.push((p, wp));
        }
        let g_len = r.count()?;
        let mut new_graphs = Vec::with_capacity(g_len);
        for _ in 0..g_len {
            let p = r.ptr()?;
            let n_len = r.count()?;
            let mut nodes = Vec::with_capacity(n_len);
            for _ in 0..n_len {
                let kind = r.u32()?;
                let a_len = r.count()?;
                let mut arcs = Vec::with_capacity(a_len);
                for _ in 0..a_len {
                    arcs.push((r.u32()?, r.i32()?));
                }
                nodes.push((kind, arcs));
            }
            new_graphs.push((p, nodes));
        }

        // 4. Core world scalars.
        let main_actor = r.opt_u32()?.map(|x| x as usize);
        let pending_main_actor = r.opt_u32()?.map(|x| x as usize);
        let time_ms = r.u32()?;
        let delta_ms = r.u32()?;
        let frame = r.u64()?;
        let seconds = r.f64()?;
        let rng = r.u64()?;
        let cinemascope = r.bool()?;
        let db_len = r.count()?;
        let mut disabled_buttons = HashSet::with_capacity(db_len);
        for _ in 0..db_len {
            disabled_buttons.insert(r.ptr()?);
        }
        let fog_active = r.bool()?;
        let engine_frozen_by = r.opt_u32()?.map(|x| x as usize);
        let current_sector = r.opt_u32()?.map(|x| x as usize);
        let as_len = r.count()?;
        let mut active_sectors = HashSet::with_capacity(as_len);
        for _ in 0..as_len {
            active_sectors.insert(r.u32()? as usize);
        }
        let sk8_fails = r.u32()?;
        let sk8_skip_prompt_pending = r.bool()?;
        let prev_sk8_wipeout = r.bool()?;
        let sk8_wait_respawn = r.bool()?;
        let shock_rocket_boost_armed = r.bool()?;
        let ladder_mantle_assist = r.f32()?;
        let ladder_mantle_dir = r.vec3()?;
        let ladder_mantle_ledge_z = r.f32()?;

        // 5. Camera controller.
        let cam_l0 = r.camera_params()?;
        let cam_l1 = r.camera_params()?;
        let cam_saved_const = r.i32()?;
        let cam_pos = r.vec3()?;
        let cam_tgt = r.vec3()?;
        let cam_mode = r.i32()?;
        let cam_const = r.i32()?;
        let cam_fpos = r.bool()?;
        let cam_ftgt = r.bool()?;
        let cam_fref = r.bool()?;
        let cam_l1_dirty = r.bool()?;
        let cam_updated = r.bool()?;

        // 6. Sound state.
        let snd_volumes = [r.i32()?, r.i32()?, r.i32()?, r.i32()?, r.i32()?];
        let snd_paused = [r.bool()?, r.bool()?, r.bool()?, r.bool()?, r.bool()?];
        let snd_stereo = r.bool()?;
        let snd_doppler = r.bool()?;
        let snd_micro = r.bool()?;
        let snd_rolloff = (r.f32()?, r.f32()?);
        let snd_fade_out = r.f32()?;
        let snd_music = r.opt_u32()?;
        let snd_ambiance = r.opt_u32()?;
        let st_len = r.count()?;
        let mut snd_saved_themes = Vec::with_capacity(st_len);
        for _ in 0..st_len {
            snd_saved_themes.push((r.opt_u32()?, r.opt_u32()?));
        }
        let es_len = r.count()?;
        let mut snd_event_slots = HashMap::with_capacity(es_len);
        for _ in 0..es_len {
            snd_event_slots.insert(r.i32()?, r.u32()?);
        }
        let sem_len = r.count()?;
        let mut snd_semaphores = HashMap::with_capacity(sem_len);
        for _ in 0..sem_len {
            snd_semaphores.insert(r.i32()?, r.i32()?);
        }
        let snd_mecha = r.opt_u32()?.map(|x| x as usize);
        let snd_last_handle = r.i32()?;
        let snd_next_handle = r.i32()?;
        let snd_marker_active = r.bool()?;
        let snd_marker_explicit = r.bool()?;
        let snd_marker_timer = r.f32()?;
        let snd_marker_period = r.f32()?;
        let snd_marker_beat = r.u32()?;

        // 7. Game flow & SaveState.
        let gf_save = r.save_state()?;
        let gf_revisit_env = r.i32()?;
        let txt_len = r.count()?;
        let mut gf_texts = BTreeMap::new();
        for _ in 0..txt_len {
            let slot = r.i32()?;
            let pos = [r.f32()?, r.f32()?];
            let size = r.f32()?;
            let text = r.string()?;
            let align = match r.u8()? {
                1 => TextAlign::Center,
                2 => TextAlign::Right,
                _ => TextAlign::Left,
            };
            let alpha = r.f32()?;
            let color = r.fixed::<3>()?;
            let ttl = r.f32()?;
            gf_texts.insert(slot, HudText { slot, pos, size, text, align, alpha, color, ttl });
        }
        let tc_len = r.count()?;
        let mut gf_text_colors = BTreeMap::new();
        for _ in 0..tc_len {
            gf_text_colors.insert(r.i32()?, r.fixed::<3>()?);
        }
        let gf_default_color = r.fixed::<3>()?;
        let ft_len = r.count()?;
        let mut gf_fade_targets = BTreeMap::new();
        for _ in 0..ft_len {
            gf_fade_targets.insert(r.i32()?, r.f32()?);
        }

        // 8. Cheap lists.
        let cl_len = r.count()?;
        let mut cheap_lists = Vec::with_capacity(cl_len);
        for _ in 0..cl_len {
            let owner = r.u32()? as usize;
            let capacity = r.u32()? as usize;
            let item_len = r.count()?;
            let mut items = Vec::with_capacity(item_len);
            for _ in 0..item_len {
                items.push(CheapCharacter {
                    position: r.vec3()?,
                    direction: r.vec3()?,
                    active: r.bool()?,
                    deactivated_at: r.opt_u32()?,
                });
            }
            let min_dist_sq = r.f32()?;
            let max_dist_sq = r.f32()?;
            let timer_ms = r.u32()?;
            let mode = r.u8()?;
            let options = r.u32()?;
            let closest = r.u32()? as usize;
            let furthest = r.u32()? as usize;
            let reactivated = r.u32()? as usize;
            let aura = if r.bool()? {
                Some(CheapAura {
                    material: r.opt_ptr()?,
                    size: r.vec3()?,
                    alpha: r.f32()?,
                    alpha_wobble: r.f32()?,
                })
            } else {
                None
            };
            cheap_lists.push(CheapList {
                owner,
                capacity,
                items,
                min_dist_sq,
                max_dist_sq,
                timer_ms,
                mode,
                options,
                closest,
                furthest,
                reactivated,
                aura,
            });
        }

        // 9. Material overrides & cutscene counters/anchors.
        let to_len = r.count()?;
        let mut texture_offsets = HashMap::with_capacity(to_len);
        for _ in 0..to_len {
            texture_offsets.insert(r.ptr()?, [r.f32()?, r.f32()?]);
        }
        let ms_len = r.count()?;
        let mut material_skins = HashMap::with_capacity(ms_len);
        for _ in 0..ms_len {
            material_skins.insert(r.ptr()?, r.u32()? as usize);
        }
        let msc_len = r.count()?;
        let mut material_scrolling = HashMap::with_capacity(msc_len);
        for _ in 0..msc_len {
            material_scrolling.insert(r.ptr()?, r.bool()?);
        }
        let ce_len = r.count()?;
        let mut cine_events = HashMap::with_capacity(ce_len);
        for _ in 0..ce_len {
            cine_events.insert(r.string()?, r.i32()?);
        }
        let clr_len = r.count()?;
        let mut cine_last_ref = HashMap::with_capacity(clr_len);
        for _ in 0..clr_len {
            cine_last_ref.insert(r.u32()? as usize, (r.mat4()?, r.vec3()?));
        }

        // 10. Persistent HUD / effect state.
        let fx_dissolve = r.f32()?;
        let fx_elapsed = r.f32()?;
        let hs_len = r.count()?;
        let mut fx_hud_sprites = Vec::with_capacity(hs_len);
        for _ in 0..hs_len {
            fx_hud_sprites.push(HudSprite {
                handle: r.i32()?,
                slot: r.i32()?,
                min_pct: [r.f32()?, r.f32()?],
                max_pct: [r.f32()?, r.f32()?],
                alpha: r.f32()?,
                material: r.opt_ptr()?,
                ttl: r.f32()?,
                shown_this_tick: false,
            });
        }
        let fx_combo = if r.bool()? {
            Some(CineComboHud {
                x_pct: r.f32()?,
                y_pct: r.f32()?,
                scale: r.f32()?,
                score: r.f32()?,
                combo_points: r.f32()?,
                combo_fill: r.f32()?,
                combo_active: r.bool()?,
                flash: r.f32()?,
                pulsing: r.bool()?,
            })
        } else {
            None
        };
        let fx_bonus_gauge = r.opt_f32()?;
        let fx_fade = r.f32()?;
        let fx_fade_target = r.f32()?;
        let fx_fade_speed = r.f32()?;
        let fx_music_strength = r.f32()?;
        let fx_lj_light = r.opt_ptr()?;
        let fx_lj_spark = r.opt_ptr()?;
        let fx_last_handle = r.i32()?;
        let fx_next_handle = r.i32()?;

        // --- All reads succeeded! Commit atomically into `self` ---
        self.actors = new_actors;
        self.by_data.clear();
        for (i, a) in self.actors.iter().enumerate() {
            if !a.template {
                self.by_data.insert(a.data, i);
            }
        }
        for (i, a) in self.actors.iter().enumerate() {
            self.by_data.entry(a.data).or_insert(i);
        }

        for (i, (world_m, flags)) in new_spos.into_iter().enumerate() {
            self.spos[i].world = world_m;
            self.spos[i].flags = flags;
            self.spos[i].version = self.spos[i].version.wrapping_add(1);
        }
        self.collision.follow(&self.spos);
        self.collision.follow_actors(&self.actors);

        for (p, wp) in new_wps {
            if let Some(dst) = self.waypoints.get_mut(&p) {
                *dst = wp;
            }
        }
        for (p, nodes) in new_graphs {
            if let Some(g) = self.graphs.get_mut(&p) {
                for (ni, (kind, arcs)) in nodes.into_iter().enumerate() {
                    if let Some(gn) = g.nodes.get_mut(ni) {
                        gn.kind = kind;
                        for (ai, (cap, weight)) in arcs.into_iter().enumerate() {
                            if let Some(ga) = gn.arcs.get_mut(ai) {
                                ga.capabilities = cap;
                                ga.weight = weight;
                            }
                        }
                    }
                }
            }
        }

        self.main_actor = main_actor.filter(|&i| i < self.actors.len());
        self.pending_main_actor = pending_main_actor.filter(|&i| i < self.actors.len());
        self.clock.time_ms = time_ms;
        self.clock.delta_ms = delta_ms;
        self.clock.frame = frame;
        self.clock.seconds = seconds;
        self.rng = rng;
        self.cinemascope = cinemascope;
        self.disabled_buttons = disabled_buttons;
        self.fog_active = fog_active;
        self.engine_frozen_by = engine_frozen_by.filter(|&i| i < self.actors.len());
        self.current_sector = current_sector;
        self.active_sectors = active_sectors;
        self.sk8_fails = sk8_fails;
        self.sk8_skip_prompt_pending = sk8_skip_prompt_pending;
        self.prev_sk8_wipeout = prev_sk8_wipeout;
        self.sk8_wait_respawn = sk8_wait_respawn;
        self.shock_rocket_boost_armed = shock_rocket_boost_armed;
        self.ladder_mantle_assist = ladder_mantle_assist;
        self.ladder_mantle_dir = ladder_mantle_dir;
        self.ladder_mantle_ledge_z = ladder_mantle_ledge_z;

        // Clear live input edges so no held key triggers on the restore frame.
        self.input = Default::default();
        self.input_before = Default::default();
        self.held_now.clear();
        self.held_before.clear();
        self.deferred_minds.clear();

        self.camera.layers = [cam_l0, cam_l1];
        self.camera.saved_constants_id = cam_saved_const;
        self.camera.position = cam_pos;
        self.camera.target = cam_tgt;
        self.camera.mode = cam_mode;
        self.camera.constants_id = cam_const;
        self.camera.forced_position_active = cam_fpos;
        self.camera.forced_target_active = cam_ftgt;
        self.camera.forced_ref_axis_active = cam_fref;
        self.camera.fp_view = None;
        self.camera.layer1_dirty = cam_l1_dirty;
        self.camera.updated = cam_updated;
        self.camera.shake_trauma = 0.0;
        self.camera.shake_elapsed = 0.0;
        self.camera.shake_duration = 0.0;

        self.sound.volumes = snd_volumes;
        self.sound.paused = snd_paused;
        self.sound.stereo = snd_stereo;
        self.sound.doppler = snd_doppler;
        self.sound.micro_active = snd_micro;
        self.sound.rolloff = snd_rolloff;
        self.sound.prev_music_fade_out = snd_fade_out;
        self.sound.current_music = snd_music;
        self.sound.current_ambiance = snd_ambiance;
        self.sound.saved_themes = snd_saved_themes;
        self.sound.event_slots = snd_event_slots;
        self.sound.semaphores = snd_semaphores;
        self.sound.mecha_actor = snd_mecha.filter(|&i| i < self.actors.len());
        self.sound.last_handle = snd_last_handle;
        self.sound.next_handle = snd_next_handle;
        self.sound.music_marker_active = snd_marker_active;
        self.sound.music_marker_explicit = snd_marker_explicit;
        self.sound.music_marker_timer = snd_marker_timer;
        self.sound.music_marker_period = snd_marker_period;
        self.sound.music_marker_beat = snd_marker_beat;
        self.sound.reemit_restored_audio();

        self.game_flow.save = gf_save;
        self.game_flow.save.dirty = false;
        self.game_flow.revisit_env = gf_revisit_env;
        self.game_flow.pending_map = None;
        self.game_flow.reload_requested = false;
        self.game_flow.menu_request = None;
        self.game_flow.play_video_after_level = false;
        self.game_flow.play_video_now = false;
        self.game_flow.queued_videos.clear();
        self.game_flow.texts = gf_texts;
        self.game_flow.text_colors = gf_text_colors;
        self.game_flow.default_text_color = gf_default_color;
        self.game_flow.fade_targets = gf_fade_targets;

        self.cheap_lists = cheap_lists;
        self.texture_offsets = texture_offsets;
        self.material_skins = material_skins;
        self.material_scrolling = material_scrolling;
        self.cine_events = cine_events;
        self.cine.active.clear();
        self.cine.active_camera = None;
        self.cine.last_ref = cine_last_ref;

        // Clear ephemeral transient VFX (particles, blasts, trails) while
        // preserving persistent HUD widgets, screen fade, and material handles.
        self.effects = Default::default();
        self.effects.arcane_dissolve_stage = fx_dissolve;
        self.effects.elapsed = fx_elapsed;
        self.effects.hud_sprites = fx_hud_sprites;
        self.effects.cine_combo_hud = fx_combo;
        self.effects.bonus_gauge = fx_bonus_gauge;
        self.effects.screen_fade = fx_fade;
        self.effects.screen_fade_target = fx_fade_target;
        self.effects.screen_fade_speed = fx_fade_speed;
        self.effects.music_fx_strength = fx_music_strength;
        self.effects.lockjaw_lightning_mat = fx_lj_light;
        self.effects.lockjaw_spark_mat = fx_lj_spark;
        self.effects.last_handle = fx_last_handle;
        self.effects.next_handle = fx_next_handle;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Compact deterministic little-endian binary codec
// ---------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::with_capacity(128 * 1024) }
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn i16(&mut self, v: i16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.bytes(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.bytes(&v.to_le_bytes());
    }
    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
            None => self.u8(0),
        }
    }
    fn opt_f32(&mut self, v: Option<f32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.f32(x);
            }
            None => self.u8(0),
        }
    }
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
    fn opt_vec3(&mut self, v: Option<Vec3>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.vec3(x);
            }
            None => self.u8(0),
        }
    }
    fn mat3(&mut self, m: Mat3) {
        for f in m.to_cols_array() {
            self.f32(f);
        }
    }
    fn opt_mat3(&mut self, m: Option<Mat3>) {
        match m {
            Some(x) => {
                self.u8(1);
                self.mat3(x);
            }
            None => self.u8(0),
        }
    }
    fn mat4(&mut self, m: Mat4) {
        for f in m.to_cols_array() {
            self.f32(f);
        }
    }
    fn ptr(&mut self, p: Ptr) {
        let f = match p.file {
            FileId::Fix => 0u8,
            FileId::Lvl => 1u8,
            FileId::Transit => 2u8,
        };
        self.u8(f);
        self.u32(p.offset);
    }
    fn opt_ptr(&mut self, p: Option<Ptr>) {
        match p {
            Some(x) => {
                self.u8(1);
                self.ptr(x);
            }
            None => self.u8(0),
        }
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.bytes(s.as_bytes());
    }
    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(x) => {
                self.u8(1);
                self.str(x);
            }
            None => self.u8(0),
        }
    }
    fn value(&mut self, v: &Value) {
        match v {
            Value::Void => self.u8(0),
            Value::Bool(b) => {
                self.u8(1);
                self.bool(*b);
            }
            Value::Int(i) => {
                self.u8(2);
                self.i32(*i);
            }
            Value::Float(f) => {
                self.u8(3);
                self.f32(*f);
            }
            Value::Vector(v) => {
                self.u8(4);
                self.vec3(*v);
            }
            Value::Ptr(p) => {
                self.u8(5);
                self.opt_ptr(*p);
            }
            Value::Text(t) => {
                self.u8(6);
                self.str(t);
            }
            Value::Array(items) => {
                self.u8(7);
                self.u32(items.len() as u32);
                for it in items {
                    self.value(it);
                }
            }
        }
    }
    fn opt_wait(&mut self, w: &Option<(usize, Wait)>) {
        match w {
            None => self.u8(0),
            Some((script_idx, wait)) => {
                self.u8(1);
                self.u32(*script_idx as u32);
                self.u32(wait.path.len() as u32);
                for &step in &wait.path {
                    self.u32(step);
                }
                match wait.kind {
                    WaitKind::Until(ms) => {
                        self.u8(0);
                        self.u32(ms);
                    }
                    WaitKind::ActionEnd => self.u8(1),
                }
            }
        }
    }
    fn request(&mut self, req: &Request) {
        for ax in req.axes {
            self.opt_f32(ax);
        }
        self.bool(req.own);
    }
    fn opt_touch(&mut self, t: Option<Touch>) {
        match t {
            None => self.u8(0),
            Some(t) => {
                self.u8(1);
                self.vec3(t.point);
                self.vec3(t.normal);
                self.u16(t.flags);
                self.u16(t.zdm_flags);
                self.u32(t.ai_type);
                self.opt_u32(t.mover.map(|x| x as u32));
                self.opt_ptr(t.spo);
                self.opt_u32(t.actor.map(|x| x as u32));
            }
        }
    }
    fn motion(&mut self, m: &Motion) {
        self.request(&m.proposed);
        self.request(&m.imposed);
        self.opt_vec3(m.animated);
        self.u32(m.overrides.on);
        self.u32(m.overrides.off);
        self.opt_f32(m.overrides.gravity);
        for x in m.overrides.inertia {
            self.opt_f32(x);
        }
        self.opt_vec3(m.overrides.speed_max);
        self.opt_f32(m.overrides.slide);
        for x in m.overrides.slide_factor {
            self.opt_f32(x);
        }
        self.opt_f32(m.overrides.slope_limit);
        self.bool(m.on_ground);
        self.opt_touch(m.report.ground);
        self.opt_touch(m.report.wall);
        self.opt_touch(m.report.ceiling);
        self.opt_touch(m.report.water);
        match m.platform {
            None => self.u8(0),
            Some((id, mat)) => {
                self.u8(1);
                self.u32(id as u32);
                self.mat4(mat);
            }
        }
        self.bool(m.ghost);
    }
    fn camera_params(&mut self, p: &CameraParams) {
        self.vec3(p.shift_target);
        self.vec3(p.shift_pos);
        self.f32(p.dist_min);
        self.f32(p.dist_max);
        self.f32(p.bound_dist_min);
        self.f32(p.bound_dist_max);
        self.f32(p.angle_alpha);
        self.f32(p.angle_theta);
        self.f32(p.linear_speed);
        self.f32(p.linear_inc);
        self.f32(p.linear_dec);
        self.f32(p.angular_speed);
        self.f32(p.angular_inc);
        self.f32(p.angular_dec);
        self.f32(p.target_speed);
        self.f32(p.target_inc);
        self.f32(p.target_dec);
        self.f32(p.focal);
        self.opt_u32(p.target_actor.map(|x| x as u32));
        self.opt_vec3(p.forced_target);
        self.opt_vec3(p.forced_position);
        match p.ref_axis {
            None => self.u8(0),
            Some((a, b)) => {
                self.u8(1);
                self.vec3(a);
                self.vec3(b);
            }
        }
        self.u32(p.flags);
    }
    fn save_state(&mut self, s: &SaveState) {
        self.u32(s.scalars.len() as u32);
        for (k, &v) in &s.scalars {
            self.str(k);
            self.i32(v);
        }
        self.u32(s.arrays.len() as u32);
        for (k, vals) in &s.arrays {
            self.str(k);
            self.u32(vals.len() as u32);
            for &v in vals {
                self.i32(v);
            }
        }
        for v in s.scores {
            self.i32(v);
        }
        for v in s.cages {
            self.i32(v);
        }
        self.i32(s.current_env);
        self.i32(s.cine_open);
        self.i32(s.bonus_open);
        self.bool(s.end_of_game);
        self.bool(s.auto_save_enabled);
        self.opt_str(s.last_level.as_deref());
        self.opt_str(s.furthest_level.as_deref());
        self.u32(s.completed_levels.len() as u32);
        for lv in &s.completed_levels {
            self.str(lv);
        }
        self.u32(s.unlocked_levels.len() as u32);
        for lv in &s.unlocked_levels {
            self.str(lv);
        }
        self.f64(s.play_time_secs);
        self.u64(s.updated_epoch_secs);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "Quicksave read overflow".to_owned())?;
        if end > self.data.len() {
            return Err("Unexpected end of quicksave data".to_owned());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let s = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.fixed::<2>()?))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.fixed::<2>()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.fixed::<4>()?))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.fixed::<4>()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.fixed::<8>()?))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.fixed::<4>()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.fixed::<8>()?))
    }
    fn count(&mut self) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > MAX_COLLECTION {
            return Err(format!("Quicksave collection length {n} exceeds limit"));
        }
        Ok(n)
    }
    fn opt_u32(&mut self) -> Result<Option<u32>, String> {
        Ok(if self.bool()? { Some(self.u32()?) } else { None })
    }
    fn opt_f32(&mut self) -> Result<Option<f32>, String> {
        Ok(if self.bool()? { Some(self.f32()?) } else { None })
    }
    fn vec3(&mut self) -> Result<Vec3, String> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    fn opt_vec3(&mut self) -> Result<Option<Vec3>, String> {
        Ok(if self.bool()? { Some(self.vec3()?) } else { None })
    }
    fn mat3(&mut self) -> Result<Mat3, String> {
        let mut arr = [0.0f32; 9];
        for f in &mut arr {
            *f = self.f32()?;
        }
        Ok(Mat3::from_cols_array(&arr))
    }
    fn opt_mat3(&mut self) -> Result<Option<Mat3>, String> {
        Ok(if self.bool()? { Some(self.mat3()?) } else { None })
    }
    fn mat4(&mut self) -> Result<Mat4, String> {
        let mut arr = [0.0f32; 16];
        for f in &mut arr {
            *f = self.f32()?;
        }
        Ok(Mat4::from_cols_array(&arr))
    }
    fn ptr(&mut self) -> Result<Ptr, String> {
        let file = match self.u8()? {
            0 => FileId::Fix,
            1 => FileId::Lvl,
            2 => FileId::Transit,
            other => return Err(format!("Invalid Ptr file id {other}")),
        };
        Ok(Ptr::new(file, self.u32()?))
    }
    fn opt_ptr(&mut self) -> Result<Option<Ptr>, String> {
        Ok(if self.bool()? { Some(self.ptr()?) } else { None })
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.count()?;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "Invalid UTF-8 in quicksave".to_owned())
    }
    fn opt_string(&mut self) -> Result<Option<String>, String> {
        Ok(if self.bool()? { Some(self.string()?) } else { None })
    }
    fn value(&mut self) -> Result<Value, String> {
        self.value_depth(0)
    }
    fn value_depth(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 16 {
            return Err("Quicksave value recursion limit exceeded".to_owned());
        }
        Ok(match self.u8()? {
            0 => Value::Void,
            1 => Value::Bool(self.bool()?),
            2 => Value::Int(self.i32()?),
            3 => Value::Float(self.f32()?),
            4 => Value::Vector(self.vec3()?),
            5 => Value::Ptr(self.opt_ptr()?),
            6 => Value::Text(Arc::from(self.string()?)),
            7 => {
                let n = self.count()?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value_depth(depth + 1)?);
                }
                Value::Array(items)
            }
            other => return Err(format!("Unknown Value tag {other}")),
        })
    }
    fn opt_wait(&mut self) -> Result<Option<(usize, Wait)>, String> {
        if !self.bool()? {
            return Ok(None);
        }
        let script_idx = self.u32()? as usize;
        let path_len = self.count()?;
        let mut path = Vec::with_capacity(path_len);
        for _ in 0..path_len {
            path.push(self.u32()?);
        }
        let kind = match self.u8()? {
            0 => WaitKind::Until(self.u32()?),
            1 => WaitKind::ActionEnd,
            other => return Err(format!("Unknown WaitKind tag {other}")),
        };
        Ok(Some((script_idx, Wait { path, kind })))
    }
    fn request(&mut self) -> Result<Request, String> {
        Ok(Request {
            axes: [self.opt_f32()?, self.opt_f32()?, self.opt_f32()?],
            own: self.bool()?,
        })
    }
    fn opt_touch(&mut self) -> Result<Option<Touch>, String> {
        if !self.bool()? {
            return Ok(None);
        }
        Ok(Some(Touch {
            point: self.vec3()?,
            normal: self.vec3()?,
            flags: self.u16()?,
            zdm_flags: self.u16()?,
            ai_type: self.u32()?,
            mover: self.opt_u32()?.map(|x| x as usize),
            spo: self.opt_ptr()?,
            actor: self.opt_u32()?.map(|x| x as usize),
        }))
    }
    fn motion(&mut self) -> Result<Motion, String> {
        let proposed = self.request()?;
        let imposed = self.request()?;
        let animated = self.opt_vec3()?;
        let overrides = MechanicsOverride {
            on: self.u32()?,
            off: self.u32()?,
            gravity: self.opt_f32()?,
            inertia: [self.opt_f32()?, self.opt_f32()?, self.opt_f32()?],
            speed_max: self.opt_vec3()?,
            slide: self.opt_f32()?,
            slide_factor: [self.opt_f32()?, self.opt_f32()?, self.opt_f32()?],
            slope_limit: self.opt_f32()?,
        };
        let on_ground = self.bool()?;
        let report = CollisionReport {
            ground: self.opt_touch()?,
            wall: self.opt_touch()?,
            ceiling: self.opt_touch()?,
            water: self.opt_touch()?,
        };
        let platform = if self.bool()? {
            Some((self.u32()? as usize, self.mat4()?))
        } else {
            None
        };
        let ghost = self.bool()?;
        Ok(Motion { proposed, imposed, animated, overrides, on_ground, report, platform, ghost })
    }
    fn camera_params(&mut self) -> Result<CameraParams, String> {
        Ok(CameraParams {
            shift_target: self.vec3()?,
            shift_pos: self.vec3()?,
            dist_min: self.f32()?,
            dist_max: self.f32()?,
            bound_dist_min: self.f32()?,
            bound_dist_max: self.f32()?,
            angle_alpha: self.f32()?,
            angle_theta: self.f32()?,
            linear_speed: self.f32()?,
            linear_inc: self.f32()?,
            linear_dec: self.f32()?,
            angular_speed: self.f32()?,
            angular_inc: self.f32()?,
            angular_dec: self.f32()?,
            target_speed: self.f32()?,
            target_inc: self.f32()?,
            target_dec: self.f32()?,
            focal: self.f32()?,
            target_actor: self.opt_u32()?.map(|x| x as usize),
            forced_target: self.opt_vec3()?,
            forced_position: self.opt_vec3()?,
            ref_axis: if self.bool()? { Some((self.vec3()?, self.vec3()?)) } else { None },
            flags: self.u32()?,
        })
    }
    fn save_state(&mut self) -> Result<SaveState, String> {
        let sc_len = self.count()?;
        let mut scalars = BTreeMap::new();
        for _ in 0..sc_len {
            scalars.insert(self.string()?, self.i32()?);
        }
        let ar_len = self.count()?;
        let mut arrays = BTreeMap::new();
        for _ in 0..ar_len {
            let k = self.string()?;
            let n = self.count()?;
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                vals.push(self.i32()?);
            }
            arrays.insert(k, vals);
        }
        let mut scores = [0i32; 16];
        for s in &mut scores {
            *s = self.i32()?;
        }
        let mut cages = [0i32; 16];
        for c in &mut cages {
            *c = self.i32()?;
        }
        let current_env = self.i32()?;
        let cine_open = self.i32()?;
        let bonus_open = self.i32()?;
        let end_of_game = self.bool()?;
        let auto_save_enabled = self.bool()?;
        let last_level = self.opt_string()?;
        let furthest_level = self.opt_string()?;
        let comp_len = self.count()?;
        let mut completed_levels = BTreeSet::new();
        for _ in 0..comp_len {
            completed_levels.insert(self.string()?);
        }
        let unl_len = self.count()?;
        let mut unlocked_levels = BTreeSet::new();
        for _ in 0..unl_len {
            unlocked_levels.insert(self.string()?);
        }
        let play_time_secs = self.f64()?;
        let updated_epoch_secs = self.u64()?;
        let mut s = SaveState {
            scalars,
            arrays,
            scores,
            cages,
            current_env,
            cine_open,
            bonus_open,
            end_of_game,
            auto_save_enabled,
            last_level,
            furthest_level,
            completed_levels,
            unlocked_levels,
            play_time_secs,
            updated_epoch_secs,
            dirty: false,
        };
        s.normalize_progression();
        Ok(s)
    }
}
