//! Real-time in-engine cutscene player (`StartCine`, `IsCinePlaying`,
//! `EndCine`, `CINEGetGenerateEvent`).
//!
//! Cutscenes are authored in each level's `CIN_tdstCinematiqueManager`
//! (`r3_data::level::cine::Cinematics`). Each active cutscene drives its
//! participating actors directly from the level's animation bank (`banks[1]`)
//! anchored at each track's `ref_node` world transform, fires timed voice /
//! fade / sound events as frames are crossed, and transitions each actor to
//! its `end_state` / `end_comport` upon completion.

use std::collections::HashMap;

use glam::Mat4;
use r3_data::level::cine::{CineTrack, Cinematics, Cinematique};
use r3_data::level::memory::Ptr;
use r3_data::level::Level;

use crate::sound::SoundCategory;
use crate::world::{custom_bits, ActorId, CineAnimOverride, World};

/// Loaded cutscene catalog and currently playing cutscenes for a [`World`].
#[derive(Debug, Clone, Default)]
pub struct CinePlayer {
    /// Cutscenes indexed by lowercase name.
    pub(crate) catalog: HashMap<String, Cinematique>,
    /// World transforms of every `ref_node` referenced by tracks in the level.
    pub(crate) ref_transforms: HashMap<Ptr, Mat4>,
    /// Currently playing cutscenes.
    pub(crate) active: Vec<ActiveCine>,
    /// Latest world-space camera transform `(mat, pos, fwd)` sampled from an
    /// active cutscene track's embedded camera channel (`NTTO.flags & 0xff == 6`).
    pub(crate) active_camera: Option<(Mat4, glam::Vec3, glam::Vec3)>,
    /// Per-actor `(ref_transform, final_pos)` from the last finished cutscene
    /// track, so chained cutscenes whose subsequent tracks omit `ref_node`
    /// (`cine_swamp60_01_03` `Ray_Cine`, `cine_kna10teensy_01..07`,
    /// `cine_flash10_01_02`) stay anchored at the same reference frame instead
    /// of double-applying root channel displacement.
    pub(crate) last_ref: HashMap<ActorId, (Mat4, glam::Vec3)>,
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveCine {
    pub name: String,
    pub key: String,
    pub tracks: Vec<ActiveTrack>,
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveTrack {
    pub actor: ActorId,
    pub bank: usize,
    pub a3d: u16,
    pub fps: f32,
    pub frames: f32,
    pub frame: f32,
    pub ref_transform: Mat4,
    pub hide_state: Option<Ptr>,
    pub end_channel: Option<u16>,
    pub end_state: Option<Ptr>,
    pub end_comport: Option<Ptr>,
    pub end_reflex: Option<Ptr>,
    pub restore_ai_on_end: bool,
    pub restore_mechanics_on_end: bool,
    pub events: Vec<r3_data::level::cine::CineEvent>,
    /// Linked level SPOs driven by channels of this track:
    /// `(spo_index, channel_id, frame0_channel_world_inv)`.
    pub spo_links: Vec<(usize, i16, Option<Mat4>)>,
    pub finished: bool,
}

impl CinePlayer {
    pub fn from_level(level: &Level) -> CinePlayer {
        let cinematics = Cinematics::read(level).unwrap_or_default();
        let mut catalog = HashMap::new();
        let mut ref_transforms = HashMap::new();
        for c in cinematics.entries {
            for t in &c.tracks {
                if let Some(rn) = t.ref_node {
                    ref_transforms.entry(rn).or_insert_with(|| {
                        level
                            .scene
                            .nodes
                            .iter()
                            .position(|n| n.at == rn || n.data == Some(rn))
                            .map(|nid| Mat4::from_cols_array_2d(&level.scene.world_transform(nid)))
                            .unwrap_or(Mat4::IDENTITY)
                    });
                }
            }
            catalog.insert(c.name.to_ascii_lowercase(), c);
        }
        CinePlayer { catalog, ref_transforms, active: Vec::new(), active_camera: None, last_ref: HashMap::new() }
    }

    pub fn is_playing(&self, name: &str) -> bool {
        let key = name.trim().to_ascii_lowercase();
        if key.is_empty() {
            !self.active.is_empty()
        } else {
            self.active.iter().any(|c| c.key == key)
        }
    }

    pub fn active_names(&self) -> Vec<&str> {
        self.active.iter().map(|c| c.name.as_str()).collect()
    }
}

impl World {
    /// Starts a named in-engine cutscene (`StartCine("cine_intro17_01")`).
    pub fn start_cine(&mut self, name: &str) {
        let key = name.trim().to_ascii_lowercase();
        if key.is_empty() || self.is_cine_playing(&key) {
            return;
        }
        let Some(def) = self.cine.catalog.get(&key).cloned() else {
            log::debug!("StartCine({name:?}): not found in level cinematics");
            return;
        };
        let mut tracks = Vec::new();
        for t in &def.tracks {
            if let Some(at) = self.bind_cine_track(t) {
                tracks.push(at);
            }
        }
        if tracks.is_empty() {
            return;
        }
        log::info!("StartCine({:?}): {} track(s)", def.name, tracks.len());
        self.cine.active.push(ActiveCine { name: def.name, key, tracks });
    }

    fn bind_cine_track(&mut self, t: &CineTrack) -> Option<ActiveTrack> {
        let perso = t.perso?;
        let actor_id = *self.by_data.get(&perso)?;
        // Level bank 0 is `banks[1]` (fix is `banks[0]`). Fall back to bank 0 if needed.
        let bank = if self.banks.get(1).is_some_and(|b| (t.a3d as usize) < b.a3d.len()) {
            1
        } else if self.banks.first().is_some_and(|b| (t.a3d as usize) < b.a3d.len()) {
            0
        } else {
            return None;
        };
        let ref_transform = t
            .ref_node
            .and_then(|rn| self.cine.ref_transforms.get(&rn).copied())
            .or_else(|| {
                let &(prev_ref, prev_end) = self.cine.last_ref.get(&actor_id)?;
                ((self.actors[actor_id].position() - prev_end).length() < 0.1).then_some(prev_ref)
            })
            .unwrap_or_else(|| self.actors[actor_id].transform);
        let frames = t
            .frames
            .max(self.banks[bank].frames(t.a3d as usize).unwrap_or(1) as u16)
            .max(1) as f32;
        let fps = (t.fps.max(1)) as f32;
        let actor = &mut self.actors[actor_id];
        actor.active = true;
        actor.spo_flags &= !2; // visible
        actor.custom_bits &= !(custom_bits::NO_ANIM | custom_bits::NOT_ON_SCREEN);
        if t.disable_ai {
            actor.custom_bits |= custom_bits::NO_AI;
        }
        if t.disable_mechanics {
            actor.custom_bits |= custom_bits::NO_MECHANICS;
        }
        actor.custom_bits |= custom_bits::IN_CINE;
        actor.transform = ref_transform;
        actor.prev_transform = ref_transform;
        actor.speed = glam::Vec3::ZERO;
        actor.blend = None;
        // Match `Rayman3.exe` `CIN_vStartCine` (`0x45edfc..0x45ef7d`): non-overlay
        // tracks switch `3DData->0x08` (`action_root`) to the track's synthetic
        // cutscene state (`+0x114`) so `IsInAction(end_state)` stays false while
        // the cutscene plays.
        if !t.is_overlay {
            if let Some(hs) = t.hide_state {
                actor.action_root = Some(hs);
            }
        }
        actor.cine_anim = Some(CineAnimOverride { bank, a3d: t.a3d, frame: 0.0, fps });
        self.clear_sub_animations(actor_id);
        if t.start_comport.is_some() || t.start_reflex.is_some() {
            self.change_comport(actor_id, t.start_comport.map(Some), t.start_reflex.map(Some));
        }
        if let Some(music_ev) = t.music_event {
            self.sound.emit_theme_event(music_ev);
        }
        let pose0 = if t.spo_links.is_empty() {
            None
        } else {
            self.banks[bank].pose(t.a3d as usize, 0.0).ok()
        };
        let spo_links: Vec<(usize, i16, Option<Mat4>)> = t
            .spo_links
            .iter()
            .filter_map(|&(spo_ptr, ch_id)| {
                let spo_idx = *self.spo_by_at.get(&spo_ptr)?;
                let inv0 = pose0.as_ref().and_then(|p| {
                    let ch = p.channels.iter().find(|c| c.id == ch_id)?;
                    let w0 = ref_transform * Mat4::from_cols_array_2d(&ch.world);
                    (w0.determinant().abs() > 1e-6).then(|| w0.inverse())
                });
                Some((spo_idx, ch_id, inv0))
            })
            .collect();
        Some(ActiveTrack {
            actor: actor_id,
            bank,
            a3d: t.a3d,
            fps,
            frames,
            frame: 0.0,
            ref_transform,
            hide_state: if t.is_overlay { None } else { t.hide_state },
            end_channel: t.end_channel,
            end_state: t.end_state,
            end_comport: t.end_comport,
            end_reflex: t.end_reflex,
            restore_ai_on_end: t.restore_ai_on_end,
            restore_mechanics_on_end: t.restore_mechanics_on_end,
            events: t.events.clone(),
            spo_links,
            finished: false,
        })
    }

    /// Queries whether `name` (or any cutscene when empty) is currently playing,
    /// matching `Rayman3.exe` `CIN_bIsCinePlaying` (`0x45e780`): any matching
    /// cutscene whose tracks have all reached their final frame (`finished`) is
    /// finalized right here (`finish_cine`, applying `end_state` / `end_comport`)
    /// before returning `false`. This preserves the original order where an AI
    /// script (e.g. `lept_15` `NIN_m_RefluxLept15.rule[13]`) can test
    /// `!IsInAction(end_state)` BEFORE `!IsCinePlaying(...)` transitions the
    /// actor into `end_state`.
    pub fn is_cine_playing(&mut self, name: &str) -> bool {
        let key = name.trim().to_ascii_lowercase();
        let mut to_finish = Vec::new();
        let mut remaining = Vec::new();
        let mut still_playing = false;
        for c in std::mem::take(&mut self.cine.active) {
            let matches = key.is_empty() || c.key == key;
            if matches && c.tracks.iter().all(|tr| tr.finished) {
                to_finish.push(c);
            } else {
                if matches {
                    still_playing = true;
                }
                remaining.push(c);
            }
        }
        self.cine.active = remaining;
        if self.cine.active.is_empty() {
            self.cine.active_camera = None;
        }
        for c in to_finish {
            self.finish_cine(c);
        }
        still_playing
    }

    /// Stops a playing cutscene early (`EndCine("cine_intro17_01")`).
    pub fn end_cine(&mut self, name: &str) {
        let key = name.trim().to_ascii_lowercase();
        let mut to_finish = Vec::new();
        let mut remaining = Vec::new();
        for c in std::mem::take(&mut self.cine.active) {
            if key.is_empty() || c.key == key {
                to_finish.push(c);
            } else {
                remaining.push(c);
            }
        }
        self.cine.active = remaining;
        for c in to_finish {
            self.finish_cine(c);
        }
    }

    /// Advances all playing cutscenes by `dt` seconds, emits timed voice /
    /// fade / user / sound events, and drives `StdCamer` when a track carries
    /// an embedded cutscene camera channel (`NTTO.flags & 0xff == 6`).
    pub(crate) fn step_cines(&mut self, dt: f32) {
        self.cine_events.clear();
        self.cine.active_camera = None;
        if self.cine.active.is_empty() {
            return;
        }
        // Match `Rayman3.exe` (`0x4518a9` -> `0x4518f0` -> `0x45d850`):
        // finalize any cutscene whose tracks already finished on the PREVIOUS
        // tick (if no AI script polled `IsCinePlaying` for it on that tick)
        // BEFORE advancing active tracks for this tick. Tracks that reach
        // `tr.frames` on THIS tick are marked `finished = true` and finalized
        // lazily by `IsCinePlaying` during this tick's AI pass (or here at the
        // start of the next tick), so `!IsInAction(end_state)` still sees the
        // cutscene state before `!IsCinePlaying(...)` fires.
        let mut already_done = Vec::new();
        let mut active = Vec::new();
        for c in std::mem::take(&mut self.cine.active) {
            if c.tracks.iter().all(|tr| tr.finished) {
                already_done.push(c);
            } else {
                active.push(c);
            }
        }
        for c in already_done {
            self.finish_cine(c);
        }
        if active.is_empty() {
            return;
        }
        let mut sounds_to_emit: Vec<(u32, ActorId)> = Vec::new();
        let mut cine_cam: Option<(Mat4, glam::Vec3, glam::Vec3)> = None;

        // Clear per-tick actor user events for tracks whose normal animation
        // advance is suspended during cutscene playback.
        for cine in &active {
            for tr in &cine.tracks {
                if let Some(a) = self.actors.get_mut(tr.actor) {
                    a.user_events = 0;
                }
            }
        }

        for cine in &mut active {
            for tr in &mut cine.tracks {
                if tr.finished {
                    continue;
                }
                let before = tr.frame;
                let after = before + dt * tr.fps;
                // Fire events crossed in [before, after) — include frame 0 on first tick.
                let first_tick = before == 0.0;
                for ev in &tr.events {
                    let f = ev.frame as f32;
                    let crossed = if first_tick { f >= 0.0 && f < after.max(0.5) } else { before <= f && f < after };
                    if !crossed {
                        continue;
                    }
                    match ev.kind {
                        // Cutscene generate event queried by `CINEGetGenerateEvent`:
                        // positive values (e.g. +11) cue voice/subtitle lines,
                        // negative values (-1 fast, -2 slow) cue screen fades.
                        2 => {
                            let val = ev.code as i32;
                            if val > 0 {
                                self.cine_events.insert(cine.key.clone(), val);
                            } else if val < 0 {
                                self.cine_events.entry(cine.key.clone()).or_insert(val);
                            }
                        }
                        // Actor user event queried by `UserEvent_IsSet(n)` (`code = 6 + n`).
                        3 => {
                            if (6..38).contains(&ev.code) {
                                let bit = (ev.code - 6) as u8;
                                if let Some(a) = self.actors.get_mut(tr.actor) {
                                    a.user_events |= 1u32 << bit;
                                    a.user_event_channels[bit as usize] = ev.channel;
                                }
                            }
                        }
                        // Embedded DARE sound effect (`code` is the sound event ID).
                        // Skip state-exit `Stop_*` events (`byte 2 == 0xFF`) during normal
                        // playback — those fire in `finish_cine` when the track ends.
                        _ if (ev.kind & 0xFF) == 0 && ev.code >= 0x10000 && ev.code != u32::MAX => {
                            if ((ev.kind >> 16) & 0xFF) != 0xFF {
                                sounds_to_emit.push((ev.code, tr.actor));
                            }
                        }
                        _ => {}
                    }
                }
                tr.frame = after;
                let clamped = after.min((tr.frames - 1.0).max(0.0));
                if let Some(a) = self.actors.get_mut(tr.actor) {
                    a.transform = tr.ref_transform;
                    a.prev_transform = tr.ref_transform;
                    a.cine_anim = Some(CineAnimOverride { bank: tr.bank, a3d: tr.a3d, frame: clamped, fps: tr.fps });
                }
                if !tr.spo_links.is_empty() {
                    if let Some(pose) = self.banks.get(tr.bank).and_then(|b| b.pose(tr.a3d as usize, clamped).ok()) {
                        for &(spo_idx, ch_id, inv0) in &tr.spo_links {
                            if let Some(ch) = pose.channels.iter().find(|c| c.id == ch_id) {
                                let wf = tr.ref_transform * Mat4::from_cols_array_2d(&ch.world);
                                if wf.w_axis.is_finite() {
                                    let spo = &mut self.spos[spo_idx];
                                    spo.world = match inv0 {
                                        Some(i0) => wf * i0 * spo.rest,
                                        None => wf,
                                    };
                                    spo.version = spo.version.wrapping_add(1);
                                }
                            }
                        }
                    }
                }
                if cine_cam.is_none() {
                    if let Some(local_cam) = self.banks.get(tr.bank).and_then(|b| b.camera_channel(tr.a3d as usize, clamped)) {
                        let raw = tr.ref_transform * Mat4::from_cols_array_2d(&local_cam);
                        let pos = raw.w_axis.truncate();
                        // Cutscene camera channels (`NTTO.flags & 0xff == 6`) aim along `+Y`.
                        let fwd = raw.y_axis.truncate().normalize_or_zero();
                        if pos.is_finite() && fwd.length_squared() > 0.25 {
                            let y = -fwd;
                            let up = raw.z_axis.truncate().normalize_or(glam::Vec3::Z);
                            let x = y.cross(up).normalize_or(glam::Vec3::X);
                            let z = x.cross(y).normalize_or(glam::Vec3::Z);
                            let mut ortho = Mat4::from_mat3(glam::Mat3::from_cols(x, y, z));
                            ortho.w_axis = pos.extend(1.0);
                            cine_cam = Some((ortho, pos, fwd));
                        }
                    }
                }
                if after >= tr.frames {
                    tr.finished = true;
                }
            }
        }

        self.cine.active_camera = cine_cam;
        self.apply_cine_camera();
        self.cine.active = active;
        for (event_id, actor_id) in sounds_to_emit {
            // Cutscene SFX play full-volume (2D) so wide camera cuts never
            // attenuate scripted footsteps, hits, or gags to silence.
            self.sound.emit_play(SoundCategory::Sound, event_id, Some(actor_id), None);
        }
    }

    /// Samples embedded camera channels (`NTTO.flags & 0xff == 6`) from regular
    /// actor animation states during `cinemascope` cutscenes that do not use
    /// `StartCine` (such as `Tower_40` Reflux intro, Phase 1→2, Phase 2→3, and
    /// ending cutscenes where `YAM_mRefluxTow40`, `YAM_mRay_Cine`, and
    /// `YAM_mRflyCine` carry authored camera bones in their states).
    ///
    /// Prefers actors whose animation is still playing (`!action_ended`) over
    /// actors parked on their last frame so hand-offs like `Reflux.state59` ->
    /// `YAM_mRay_Cine.state3` switch cleanly without ever dropping `StdCamer`
    /// onto the floor.
    pub(crate) fn sample_actor_cine_camera(&mut self) {
        let director_cine = self
            .find("ODA_Director")
            .and_then(|d| self.actors[d].mind.as_ref())
            .and_then(|m| m.vars.get(190))
            .is_some_and(|v| v.int() > 0);
        if self.cine.active_camera.is_some() || (!self.cinemascope && !director_cine) {
            return;
        }
        let mut playing_cam: Option<(Mat4, glam::Vec3, glam::Vec3)> = None;
        let mut fallback_cam: Option<(Mat4, glam::Vec3, glam::Vec3)> = None;
        for a in &self.actors {
            if !a.active || a.template || !a.visible() || a.cine_anim.is_some() {
                continue;
            }
            let Some((bank, a3d)) = a.state.and_then(|s| self.states.get(&s)).and_then(|s| s.animation) else {
                continue;
            };
            let Some(local_cam) = self.banks.get(bank).and_then(|b| b.camera_channel(a3d as usize, a.frame)) else {
                continue;
            };
            let raw = a.render_transform() * Mat4::from_cols_array_2d(&local_cam);
            let pos = raw.w_axis.truncate();
            // Cutscene camera channels (`NTTO.flags & 0xff == 6`) aim along `+Y`.
            let fwd = raw.y_axis.truncate().normalize_or_zero();
            if !pos.is_finite() || fwd.length_squared() <= 0.25 {
                continue;
            }
            let y = -fwd;
            let up = raw.z_axis.truncate().normalize_or(glam::Vec3::Z);
            let x = y.cross(up).normalize_or(glam::Vec3::X);
            let z = x.cross(y).normalize_or(glam::Vec3::Z);
            let mut ortho = Mat4::from_mat3(glam::Mat3::from_cols(x, y, z));
            ortho.w_axis = pos.extend(1.0);
            let entry = (ortho, pos, fwd);
            if !a.action_ended {
                playing_cam = Some(entry);
                break;
            } else if fallback_cam.is_none() {
                fallback_cam = Some(entry);
            }
        }
        self.cine.active_camera = playing_cam.or(fallback_cam);
    }

    /// Re-applies the active cutscene camera channel onto `StdCamer` and
    /// `self.camera` so `StdCamer.rule[1]`'s `Cam_UpdatePosition` does not
    /// clobber embedded cutscene camera cuts.
    pub(crate) fn apply_cine_camera(&mut self) {
        if let Some((cam_mat, cam_pos, cam_fwd)) = self.cine.active_camera {
            if let Some(cam_id) = self.find("StdCamer") {
                self.actors[cam_id].transform = cam_mat;
                self.actors[cam_id].prev_transform = cam_mat;
            }
            self.camera.position = cam_pos;
            self.camera.target = cam_pos + cam_fwd * 5.0;
            self.camera.updated = true;
        }
    }

    fn finish_cine(&mut self, cine: ActiveCine) {
        log::info!("EndCine({:?})", cine.name);
        for tr in cine.tracks {
            // Snap any cutscene-animated SPOs (`track + 0x178`, e.g. `Knaar_10`
            // `cine_kna10_03` breakable stone wall chunks) to their final pose
            // even when the cutscene ends early via `EndCine`.
            if !tr.spo_links.is_empty() {
                let end_f = (tr.frames - 1.0).max(0.0);
                if let Some(pose) = self.banks.get(tr.bank).and_then(|b| b.pose(tr.a3d as usize, end_f).ok()) {
                    for &(spo_idx, ch_id, inv0) in &tr.spo_links {
                        if let Some(ch) = pose.channels.iter().find(|c| c.id == ch_id) {
                            let wf = tr.ref_transform * Mat4::from_cols_array_2d(&ch.world);
                            if wf.w_axis.is_finite() {
                                let spo = &mut self.spos[spo_idx];
                                spo.world = match inv0 {
                                    Some(i0) => wf * i0 * spo.rest,
                                    None => wf,
                                };
                                spo.version = spo.version.wrapping_add(1);
                            }
                        }
                    }
                }
            }
            // Fire any state-exit `Stop_*` sound events attached to this track.
            for ev in &tr.events {
                if (ev.kind & 0xFF) == 0 && ((ev.kind >> 16) & 0xFF) == 0xFF && ev.code >= 0x10000 && ev.code != u32::MAX {
                    self.sound.emit_play(SoundCategory::Sound, ev.code, Some(tr.actor), None);
                }
            }
            // Copy final world position from the track's designated end channel
            // (`+0x128 != 0`, channel `+0x12A`; `Rayman3.exe` `0x45ea17..0x45ea6b`).
            // Tracks with `end_channel == None` leave the actor at its current
            // transform (never misplacing feet at the pelvis channel).
            let final_mat = tr.end_channel.and_then(|ch_id| {
                let pose = self
                    .banks
                    .get(tr.bank)?
                    .pose(tr.a3d as usize, (tr.frames - 1.0).max(0.0))
                    .ok()?;
                let ch = pose.channels.iter().find(|c| c.id == ch_id as i16)?;
                Some(tr.ref_transform * glam::Mat4::from_cols_array_2d(&ch.world))
            });
            if let Some(a) = self.actors.get_mut(tr.actor) {
                a.cine_anim = None;
                a.custom_bits &= !custom_bits::IN_CINE;
                if tr.restore_ai_on_end {
                    a.custom_bits &= !custom_bits::NO_AI;
                }
                if tr.restore_mechanics_on_end {
                    a.custom_bits &= !custom_bits::NO_MECHANICS;
                }
                if let Some(mat) = final_mat {
                    let pos = mat.w_axis.truncate();
                    if pos.is_finite() {
                        a.set_position(pos);
                        a.prev_transform = a.transform;
                        self.cine.last_ref.insert(tr.actor, (tr.ref_transform, pos));
                    }
                }
            }
            let mut applied_end_state = false;
            if let Some(st) = tr.end_state {
                if self.states.contains_key(&st) {
                    self.change_action_from(tr.actor, Some(st), false, 0.0, true);
                    applied_end_state = true;
                }
            }
            if !applied_end_state {
                if let Some(a) = self.actors.get_mut(tr.actor) {
                    if tr.hide_state.is_some() && a.action_root == tr.hide_state {
                        a.action_root = a.state;
                    }
                }
            }
            if tr.end_comport.is_some() || tr.end_reflex.is_some() {
                self.change_comport(tr.actor, tr.end_comport.map(Some), tr.end_reflex.map(Some));
            }
        }
    }
}
