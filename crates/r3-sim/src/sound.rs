//! Script sound commands (`SND_*`) and animation sound events (`AnimEvent`
//! with `kind == 0`).
//!
//! The simulation stays headless and device-independent: scripts and animation
//! frames push [`SoundCommand`]s into [`SoundState`], which the host (the
//! viewer's audio engine) drains each frame via [`World::take_sound_commands`]
//! and feeds real playback status back via [`World::set_sound_playback_status`].

use std::collections::{HashMap, HashSet};

use glam::Vec3;

use crate::value::Value;
use crate::world::{ActorId, World};

/// Audio bus / request kind matching Rayman 3's DARE categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SoundCategory {
    Sound,
    Voice,
    Music,
    Ambiance,
    Menu,
    Jingle,
}

impl SoundCategory {
    fn vol_index(self) -> usize {
        match self {
            SoundCategory::Sound => 0,
            SoundCategory::Voice => 1,
            SoundCategory::Music | SoundCategory::Jingle => 2,
            SoundCategory::Ambiance => 3,
            SoundCategory::Menu => 4,
        }
    }
}

/// A command emitted by scripts or animation events for the host audio engine.
#[derive(Debug, Clone)]
pub enum SoundCommand {
    /// Play a DARE sound event (`CEventResData` `uuid_id`). Note that some
    /// events in `.HXC` have `EventAction::Stop` — the audio engine checks the
    /// resolved event action and stops the target if so.
    Play {
        handle: i32,
        category: SoundCategory,
        event_id: u32,
        actor: Option<ActorId>,
        position: Option<Vec3>,
        rolloff: Option<(f32, f32)>,
    },
    StopCategory(SoundCategory),
    /// Fade out looping sounds attached to an actor that was killed or deactivated.
    StopActor(ActorId),
    StopAll,
    /// Set category volume (`0.0..=1.0`), optionally fading over `fade_secs`.
    SetVolume {
        category: SoundCategory,
        volume: f32,
        fade_secs: f32,
    },
    SetPaused {
        category: Option<SoundCategory>,
        paused: bool,
    },
    SetPrevMusicFadeOut(f32),
    SetStereo(bool),
    LoadBank(String),
    UnloadBank(String),
}

/// Default 3D attenuation distances (near full-volume radius, far silence radius).
pub const DEFAULT_ROLLOFF: (f32, f32) = (6.0, 50.0);

/// Wide arena-filling 3D attenuation distances for giant bosses and their
/// arena-wide attacks (`Tower_40` Reflux Phases 1–3, `lept_15` Final Reflux,
/// `Wood_50` Master Kaag, `Moor_19` Céloche, `Knaar_60` Reflux 1, `Fact_55` Hrolk)
/// whose actor origin sits 35–160 units below/away from the player.
pub const BOSS_ROLLOFF: (f32, f32) = (55.0, 280.0);

/// Sound system state tracked inside [`World`].
#[derive(Debug, Clone)]
pub struct SoundState {
    /// Per-category volumes on Rayman 3's `0..=127` scale:
    /// `[Sound, Voice, Music, Ambiance, Menu]`.
    pub volumes: [i32; 5],
    pub paused: [bool; 5],
    pub stereo: bool,
    pub doppler: bool,
    pub micro_active: bool,
    pub rolloff: (f32, f32),
    pub prev_music_fade_out: f32,
    pub current_music: Option<u32>,
    pub current_ambiance: Option<u32>,
    pub saved_themes: Vec<(Option<u32>, Option<u32>)>,
    pub event_slots: HashMap<i32, u32>,
    pub music_markers: HashMap<i32, String>,
    /// Beat-marker clock driven by `SND_SendMusicRequestWithMarkers` (or
    /// music-reactive levels like Teensie Highway `sk8_*`) so rhythm-synced
    /// actors (`menu_00` `Mic_mDJ`, `sk8_00/10/20` `LevelSk8_*`) receive
    /// regular beat/bar markers and screen FX stay synced to the beat.
    pub(crate) music_marker_active: bool,
    /// True when the active track was launched via `SND_SendMusicRequestWithMarkers`
    /// (e.g. `menu_00` `Mic_mDJ`) which expects a steady embedded marker tempo
    /// even during quiet intros rather than live PCM onset detection.
    pub(crate) music_marker_explicit: bool,
    pub(crate) music_marker_timer: f32,
    pub(crate) music_marker_period: f32,
    pub(crate) music_marker_beat: u32,
    /// Real-time audio-driven (or fallback beat-clock) pulse envelopes in `0..=1`.
    pub(crate) music_beat_pulse: f32,
    pub(crate) music_bass_energy: f32,
    /// True once the host audio mixer has delivered live beat/energy samples.
    live_beat_active: bool,
    last_audio_beat_count: u32,
    pub semaphores: HashMap<i32, i32>,
    pub mecha_actor: Option<ActorId>,
    pub last_handle: i32,
    pub(crate) next_handle: i32,
    external_driver: bool,
    pub(crate) voice_playing: bool,
    pub(crate) music_playing: bool,
    pub(crate) voice_fallback_timer: f32,
    /// Currently playing event IDs -> remaining headless fallback timer (secs).
    /// When `external_driver` is true, synced from the live audio mixer + pending
    /// decode queue each frame so `IsSoundPlaying(ev)` is accurate for voices & SFX.
    pub(crate) active_events: HashMap<u32, f32>,
    /// Currently playing request handles -> remaining headless fallback timer.
    pub(crate) active_handles: HashMap<i32, f32>,
    /// Most recently started voice event ID (cleared on `SND_StopVoice`).
    pub(crate) last_voice_event: Option<u32>,
    /// DARE bank metadata supplied by the host audio engine on level load:
    /// `Stop_*` event IDs (never clobber `current_music`/`current_ambiance`),
    /// `Play_A*` ambiance event IDs, `Play_MJ_*` jingle event IDs, and
    /// `Play_VD_*`/`Play_VDr_*` dialogue event IDs (promoted to `Voice` even
    /// when scripts invoke `SND_SendSoundRequest`).
    stop_events: HashSet<u32>,
    ambiance_events: HashSet<u32>,
    jingle_events: HashSet<u32>,
    dialogue_events: HashSet<u32>,
    /// Initial music/ambiance event from the level header, emitted on first tick.
    pub(crate) pending_initial_sound: Option<u32>,
    pending: Vec<SoundCommand>,
    /// Total play commands emitted (for diagnostics & tests).
    pub events_emitted: u64,
}

impl Default for SoundState {
    fn default() -> Self {
        Self {
            volumes: [127; 5],
            paused: [false; 5],
            stereo: true,
            doppler: true,
            micro_active: true,
            rolloff: DEFAULT_ROLLOFF,
            prev_music_fade_out: 1.0,
            current_music: None,
            current_ambiance: None,
            saved_themes: Vec::new(),
            event_slots: HashMap::new(),
            music_markers: HashMap::new(),
            music_marker_active: false,
            music_marker_explicit: false,
            music_marker_timer: 0.0,
            music_marker_period: 0.58,
            music_marker_beat: 0,
            music_beat_pulse: 0.0,
            music_bass_energy: 0.0,
            live_beat_active: false,
            last_audio_beat_count: 0,
            semaphores: HashMap::new(),
            mecha_actor: None,
            last_handle: 0,
            next_handle: 1,
            external_driver: false,
            voice_playing: false,
            music_playing: false,
            voice_fallback_timer: 0.0,
            active_events: HashMap::new(),
            active_handles: HashMap::new(),
            last_voice_event: None,
            stop_events: HashSet::new(),
            ambiance_events: HashSet::new(),
            jingle_events: HashSet::new(),
            dialogue_events: HashSet::new(),
            pending_initial_sound: None,
            pending: Vec::new(),
            events_emitted: 0,
        }
    }
}

impl SoundState {
    /// Resets transient sound channels after a quicksave restore and re-emits
    /// the saved music & ambiance tracks and category volumes cleanly.
    pub(crate) fn reemit_restored_audio(&mut self) {
        self.pending.clear();
        self.active_events.clear();
        self.active_handles.clear();
        self.last_voice_event = None;
        self.voice_playing = false;
        self.voice_fallback_timer = 0.0;
        self.pending_initial_sound = None;
        self.pending.push(SoundCommand::StopAll);
        let cats = [
            (0, SoundCategory::Sound),
            (1, SoundCategory::Voice),
            (2, SoundCategory::Music),
            (3, SoundCategory::Ambiance),
            (4, SoundCategory::Menu),
        ];
        for (i, cat) in cats {
            self.pending.push(SoundCommand::SetVolume {
                category: cat,
                volume: (self.volumes[i].clamp(0, 127) as f32) / 127.0,
                fade_secs: 0.0,
            });
        }
        if let Some(ev) = self.current_music {
            self.emit_play(SoundCategory::Music, ev, None, None);
        }
        if let Some(ev) = self.current_ambiance {
            self.emit_play(SoundCategory::Ambiance, ev, None, None);
        }
    }

    /// Drain queued commands for the host audio engine.
    pub fn take_commands(&mut self) -> Vec<SoundCommand> {
        std::mem::take(&mut self.pending)
    }

    /// Update playback status from a live audio backend so script queries
    /// (`SND_IsVoicePlaying`, `SND_IsMusicPlaying`, `IsSoundPlaying`,
    /// `SND_GetSend*RequestHandleState`) match real playback.
    pub fn set_playback_status(&mut self, voice_playing: bool, music_playing: bool) {
        self.external_driver = true;
        self.voice_playing = voice_playing;
        self.music_playing = music_playing;
    }

    /// Full playback sync including all active DARE event IDs and request handles
    /// from the live mixer and pending decode queue.
    pub fn set_playback_state(
        &mut self,
        voice_playing: bool,
        music_playing: bool,
        active_events: &[u32],
        active_handles: &[i32],
    ) {
        self.external_driver = true;
        self.voice_playing = voice_playing;
        self.music_playing = music_playing;
        self.active_events.clear();
        for &ev in active_events {
            if is_valid_event_id(ev) {
                self.active_events.insert(ev, 1.0);
            }
        }
        self.active_handles.clear();
        for &h in active_handles {
            if h > 0 {
                self.active_handles.insert(h, 1.0);
            }
        }
    }

    pub fn is_voice_playing(&self) -> bool {
        self.voice_playing
    }

    pub fn is_music_playing(&self) -> bool {
        self.music_playing
    }

    /// Feed live PCM-derived beat/bass analysis from the host audio mixer.
    /// Each newly detected kick/beat onset triggers `SND_GetMusicMarker(1)`
    /// (and `2` on every 4th beat) so Teensie Highway's disco rings and screen
    /// post-FX stay locked to the actual music track.
    pub fn set_music_beat_envelope(&mut self, beat_pulse: f32, bass_energy: f32, beat_count: u32, live_audio: bool) {
        self.live_beat_active = live_audio;
        if live_audio {
            self.music_beat_pulse = beat_pulse.clamp(0.0, 1.0);
            self.music_bass_energy = bass_energy.clamp(0.0, 1.0);
            if beat_count != self.last_audio_beat_count {
                let delta = beat_count.wrapping_sub(self.last_audio_beat_count);
                self.last_audio_beat_count = beat_count;
                if !self.music_marker_explicit && delta > 0 && delta < 16 {
                    self.music_marker_beat = self.music_marker_beat.wrapping_add(1);
                    self.music_markers.insert(1, "beat".to_owned());
                    if self.music_marker_beat % 4 == 0 {
                        self.music_markers.insert(2, "bar".to_owned());
                    }
                }
            }
        }
    }

    /// Current `(beat_pulse, bass_energy)` in `0.0..=1.0` for music-reactive FX.
    pub fn music_reactive_pulse(&self) -> (f32, f32) {
        if !self.music_playing || self.paused[SoundCategory::Music as usize] {
            return (0.0, 0.0);
        }
        (self.music_beat_pulse, self.music_bass_energy)
    }

    pub fn is_event_playing(&self, event_id: u32) -> bool {
        is_valid_event_id(event_id)
            && (self.active_events.contains_key(&event_id)
                || self.current_music == Some(event_id)
                || self.current_ambiance == Some(event_id))
    }

    pub(crate) fn tick(&mut self, dt: f32) {
        if self.music_playing && !self.paused[SoundCategory::Music as usize] {
            let period = self.music_marker_period.max(0.25);
            if self.music_marker_active && (self.music_marker_explicit || !self.live_beat_active) {
                self.music_marker_timer += dt;
                while self.music_marker_timer >= period {
                    self.music_marker_timer -= period;
                    self.music_marker_beat = self.music_marker_beat.wrapping_add(1);
                    if !self.live_beat_active {
                        self.music_beat_pulse = 1.0;
                    }
                    self.music_markers.insert(1, "beat".to_owned());
                    if self.music_marker_beat % 4 == 0 {
                        self.music_markers.insert(2, "bar".to_owned());
                    }
                }
            } else if !self.live_beat_active {
                self.music_marker_timer = (self.music_marker_timer + dt) % period;
            }
            if !self.live_beat_active {
                let decay = (-6.5 * dt).exp();
                self.music_beat_pulse *= decay;
                let phase = (self.music_marker_timer / period) * std::f32::consts::TAU;
                let groove = 0.35 + 0.35 * (0.5 - 0.5 * phase.cos());
                self.music_bass_energy = (self.music_bass_energy + (groove - self.music_bass_energy) * (dt * 8.0).min(1.0)).clamp(0.0, 1.0);
            }
        } else {
            self.music_beat_pulse = 0.0;
            self.music_bass_energy = 0.0;
        }
        if !self.external_driver {
            if self.voice_fallback_timer > 0.0 {
                self.voice_fallback_timer = (self.voice_fallback_timer - dt).max(0.0);
                if self.voice_fallback_timer == 0.0 {
                    self.voice_playing = false;
                }
            }
            self.active_events.retain(|_, ttl| {
                *ttl -= dt;
                *ttl > 0.0
            });
            self.active_handles.retain(|_, ttl| {
                *ttl -= dt;
                *ttl > 0.0
            });
        }
    }

    pub(crate) fn stop_actor(&mut self, actor: ActorId) {
        self.pending.push(SoundCommand::StopActor(actor));
    }

    fn alloc_handle(&mut self) -> i32 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        self.last_handle = h;
        h
    }

    /// Supply DARE bank metadata so `Stop_*` events never overwrite
    /// `current_music`/`current_ambiance`, level/sector/cutscene theme events
    /// route to the right bus (`Ambiance` vs `Jingle` vs `Music`), and
    /// `Play_VD_*`/`Play_VDr_*` dialogue events route onto the `Voice` bus.
    pub fn set_bank_info(
        &mut self,
        stop_events: HashSet<u32>,
        ambiance_events: HashSet<u32>,
        jingle_events: HashSet<u32>,
        dialogue_events: HashSet<u32>,
    ) {
        self.stop_events = stop_events;
        self.ambiance_events = ambiance_events;
        self.jingle_events = jingle_events;
        self.dialogue_events = dialogue_events;
    }

    /// Emit a level-header, sector-transition, or cutscene theme event on its
    /// appropriate bus (`Ambiance` for `Play_A*`, `Jingle` for `Play_MJ_*`,
    /// otherwise `Music`).
    pub(crate) fn emit_theme_event(&mut self, event_id: u32) -> i32 {
        let cat = if self.ambiance_events.contains(&event_id) {
            SoundCategory::Ambiance
        } else if self.jingle_events.contains(&event_id) {
            SoundCategory::Jingle
        } else {
            SoundCategory::Music
        };
        if cat == SoundCategory::Music && !self.stop_events.contains(&event_id) {
            // Level/sector theme tracks (such as Teensie Highway `sk8_00/10/20`,
            // whose `LevelSk8_*.reflex[1]` queries `SND_GetMusicMarker(1/2)`
            // without calling `SND_SendMusicRequestWithMarkers`) carry embedded
            // beat markers (~124 BPM = 0.484s/beat fallback when headless).
            self.music_marker_active = true;
            self.music_marker_explicit = false;
            self.music_marker_period = 0.484;
            self.music_marker_timer = 0.0;
            self.music_beat_pulse = 0.85;
            self.music_bass_energy = 0.55;
        }
        self.emit_play(cat, event_id, None, None)
    }

    pub(crate) fn emit_play(
        &mut self,
        category: SoundCategory,
        event_id: u32,
        actor: Option<ActorId>,
        position: Option<Vec3>,
    ) -> i32 {
        self.emit_play_with_rolloff(category, event_id, actor, position, None)
    }

    pub(crate) fn emit_play_with_rolloff(
        &mut self,
        category: SoundCategory,
        event_id: u32,
        actor: Option<ActorId>,
        position: Option<Vec3>,
        rolloff_override: Option<(f32, f32)>,
    ) -> i32 {
        if !is_valid_event_id(event_id) {
            return 0;
        }
        let category = if category == SoundCategory::Sound && self.dialogue_events.contains(&event_id) {
            SoundCategory::Voice
        } else if matches!(category, SoundCategory::Music | SoundCategory::Sound) && self.jingle_events.contains(&event_id) {
            SoundCategory::Jingle
        } else {
            category
        };
        let handle = self.alloc_handle();
        let is_stop = self.stop_events.contains(&event_id);
        if !is_stop {
            match category {
                SoundCategory::Music => {
                    self.current_music = Some(event_id);
                    self.music_playing = true;
                }
                SoundCategory::Ambiance => {
                    self.current_ambiance = Some(event_id);
                }
                SoundCategory::Voice => {
                    if let Some(prev) = self.last_voice_event.replace(event_id) {
                        if prev != event_id {
                            self.active_events.remove(&prev);
                        }
                    }
                    self.voice_playing = true;
                    if !self.external_driver {
                        // Fallback duration for headless runs without an audio backend.
                        self.voice_fallback_timer = 0.5;
                    }
                }
                _ => {}
            }
            // Record immediately so same-tick `IsSoundPlaying(ev)` / handle queries
            // observe the newly launched sound before the host audio tick runs.
            let fallback_ttl = match category {
                SoundCategory::Voice => 0.5,
                SoundCategory::Music | SoundCategory::Ambiance => 3600.0,
                _ => 0.25,
            };
            self.active_events.insert(event_id, fallback_ttl);
            self.active_handles.insert(handle, fallback_ttl);
        }
        let rolloff = matches!(category, SoundCategory::Sound | SoundCategory::Voice)
            .then_some(rolloff_override.unwrap_or(self.rolloff));
        self.pending.push(SoundCommand::Play {
            handle,
            category,
            event_id,
            actor,
            position,
            rolloff,
        });
        self.events_emitted += 1;
        handle
    }

    fn set_volume(&mut self, category: SoundCategory, raw_vol: i32, fade_secs: f32) {
        let clamped = raw_vol.clamp(0, 127);
        self.volumes[category.vol_index()] = clamped;
        self.pending.push(SoundCommand::SetVolume {
            category,
            volume: clamped as f32 / 127.0,
            fade_secs: fade_secs.max(0.0),
        });
    }

    fn set_paused(&mut self, category: Option<SoundCategory>, paused: bool) {
        match category {
            Some(c) => self.paused[c.vol_index()] = paused,
            None => self.paused = [paused; 5],
        }
        self.pending.push(SoundCommand::SetPaused { category, paused });
    }
}

fn is_valid_event_id(id: u32) -> bool {
    id != 0 && id != u32::MAX
}

fn event_id_of(v: &Value) -> u32 {
    match v {
        Value::Int(i) => *i as u32,
        Value::Float(f) => *f as i32 as u32,
        _ => u32::MAX,
    }
}

impl World {
    /// Drain all sound commands queued since the last call.
    pub fn take_sound_commands(&mut self) -> Vec<SoundCommand> {
        self.sound.take_commands()
    }

    /// Inform the simulation whether voice or music streams are currently
    /// playing in the host audio engine.
    pub fn set_sound_playback_status(&mut self, voice_playing: bool, music_playing: bool) {
        self.sound.set_playback_status(voice_playing, music_playing);
    }

    /// Sync full live audio playback state (active buses, playing DARE event
    /// IDs, and active request handles) from the host audio engine.
    pub fn set_sound_playback_state(
        &mut self,
        voice_playing: bool,
        music_playing: bool,
        active_events: &[u32],
        active_handles: &[i32],
    ) {
        self.sound.set_playback_state(voice_playing, music_playing, active_events, active_handles);
    }

    /// Supply DARE bank metadata (`Stop_*`, ambiance, jingle, and dialogue event
    /// IDs) once on level load so `Stop_*` events never clobber `current_music`
    /// / `current_ambiance`, level/sector/cutscene themes route to the right
    /// bus, and `Play_VD_*` dialogue events fired via `SND_SendSoundRequest`
    /// route onto `SoundCategory::Voice`.
    pub fn set_sound_bank_info(
        &mut self,
        stop_events: HashSet<u32>,
        ambiance_events: HashSet<u32>,
        jingle_events: HashSet<u32>,
        dialogue_events: HashSet<u32>,
    ) {
        self.sound.set_bank_info(stop_events, ambiance_events, jingle_events, dialogue_events);
    }

    pub(crate) fn sound_condition(&self, name: &str, args: &[Value]) -> Option<bool> {
        let b = match name {
            "SND_IsInStereoMode" => self.sound.stereo,
            "SND_IsMusicPlaying" => self.sound.music_playing,
            "SND_IsVoicePlaying" => self.sound.voice_playing,
            "SND_IsEventValid" => args.first().is_some_and(|v| is_valid_event_id(event_id_of(v))),
            _ => return None,
        };
        Some(b)
    }

    pub(crate) fn sound_function(&self, name: &str, args: &[Value]) -> Option<Value> {
        let v = match name {
            "SND_GetSoundHandle" => Value::Int(self.sound.last_handle),
            "IsSoundPlaying" => {
                let ev = args.first().map_or(u32::MAX, event_id_of);
                Value::Bool(self.sound.is_event_playing(ev))
            }
            "SND_GetSendSoundRequestHandleState"
            | "SND_GetSendVoiceRequestHandleState"
            | "SND_GetSendMusicRequestHandleState"
            | "SND_GetSendAmbianceRequestHandleState"
            | "SND_GetSendMenuSndRequestHandleState" => {
                let handle = args.first().map_or(0, |v| v.int());
                let active = if handle > 0 {
                    self.sound.active_handles.contains_key(&handle)
                } else {
                    match name {
                        "SND_GetSendVoiceRequestHandleState" => self.sound.voice_playing,
                        "SND_GetSendMusicRequestHandleState" => self.sound.music_playing,
                        _ => false,
                    }
                };
                Value::Int(if active { 1 } else { 0 })
            }
            "SND_GetSoundVolume" => Value::Int(self.sound.volumes[0]),
            "SND_GetVoiceVolume" => Value::Int(self.sound.volumes[1]),
            "SND_GetMusicVolume" => Value::Int(self.sound.volumes[2]),
            "SND_GetAmbianceVolume" => Value::Int(self.sound.volumes[3]),
            "SND_GetMenuSndVolume" => Value::Int(self.sound.volumes[4]),
            "SND_GetMusicMarker" => {
                let slot = args.first().map_or(0, |v| v.int());
                let s = self.sound.music_markers.get(&slot).map(String::as_str).unwrap_or("");
                Value::text(s)
            }
            _ => return None,
        };
        Some(v)
    }

    pub(crate) fn sound_procedure(&mut self, name: &str, args: &[Value], me: ActorId) -> bool {
        let arg_ev = |i: usize| args.get(i).map_or(u32::MAX, event_id_of);
        let arg_i = |i: usize| args.get(i).map_or(0, |v| v.int());
        let arg_f = |i: usize| args.get(i).map_or(0.0, |v| v.float());
        let boss_audio = self.is_boss_audio_actor(me);
        let pos = if self.cinemascope && boss_audio {
            None
        } else {
            self.actors.get(me).map(|a| a.position())
        };
        let rolloff_override = boss_audio.then_some(BOSS_ROLLOFF);

        match name {
            // --- Playback requests ---
            "SND_SendSoundRequest" | "SND_SendSoundRequestSemaphore" => {
                let ev = arg_ev(0);
                // Shock Rocket (`YAM_Poing.rule[4]`) mid-air timeout / enemy intercept
                // detonates via `macro@fix:0x0f9048` (`sound(0x3f0012)`) without emitting
                // `LaunchAGO(10026)`. Emit the full shockwave/fire/smoke blast here too
                // (automatically deduplicated against `LaunchAGO(10026)` on direct hits,
                // and skipped during `rule[6]` aiming if the suit merely expires).
                if ev == 0x003f_0012 && self.actors[me].model.as_deref() == Some("YAM_Poing") {
                    let in_flight = self.actors[me]
                        .mind
                        .as_ref()
                        .and_then(|m| m.rule)
                        .and_then(|r| self.ai.behavior_ref(r))
                        .is_some_and(|b| !b.reflex && b.index == 4);
                    if in_flight {
                        let rpos = self.actors[me].position();
                        self.effects.emit_rocket_explosion(rpos);
                    }
                }
                self.sound.emit_play_with_rolloff(SoundCategory::Sound, ev, Some(me), pos, rolloff_override);
            }
            "SND_SendVoiceRequest"
            | "SND_SendVoiceRequestWithLipsChannel"
            | "SND_SendVoiceRequestWithLipsAuto"
            | "SND_SendVoiceRequestSemaphore"
            | "SND_SendVoiceRequestWithLipsChannelSemaphore" => {
                self.sound.emit_play_with_rolloff(SoundCategory::Voice, arg_ev(0), Some(me), pos, rolloff_override);
            }
            "SND_SendMusicRequest" | "SND_SendMusicRequestSemaphore" => {
                let ev = arg_ev(0);
                self.sound.music_markers.clear();
                if self.sound.stop_events.contains(&ev) {
                    self.sound.music_marker_active = false;
                    self.sound.music_marker_explicit = false;
                } else if is_valid_event_id(ev) {
                    // Teensie Highway (`sk8_00/10/20`) starts its tracks via
                    // `SND_SendMusicRequest` (`Mic_mCheckPointSk8`) and then
                    // polls `SND_GetMusicMarker(1/2)` in `LevelSk8_*.reflex[1]`
                    // to pulse its disco rings, so keep the beat clock active.
                    self.sound.music_marker_active = true;
                    self.sound.music_marker_explicit = false;
                    self.sound.music_marker_period = 0.484;
                    self.sound.music_marker_timer = 0.0;
                    self.sound.music_marker_beat = 0;
                    self.sound.music_beat_pulse = 0.85;
                    self.sound.music_bass_energy = 0.55;
                }
                self.sound.emit_play(SoundCategory::Music, ev, None, None);
            }
            "SND_SendMusicRequestWithMarkers" => {
                self.sound.music_marker_active = true;
                self.sound.music_marker_explicit = true;
                self.sound.music_marker_period = 0.58;
                self.sound.music_marker_timer = 0.0;
                self.sound.music_marker_beat = 0;
                self.sound.music_markers.clear();
                self.sound.emit_play(SoundCategory::Music, arg_ev(0), None, None);
            }
            "SND_SendAmbianceRequest" | "SND_SendAmbianceRequestSemaphore" => {
                self.sound.emit_play(SoundCategory::Ambiance, arg_ev(0), None, None);
            }
            "SND_SendMenuSndRequest" | "SND_SendMenuSndRequestSemaphore" => {
                self.sound.emit_play(SoundCategory::Menu, arg_ev(0), None, None);
            }
            "SND_SendJingleRequest" => {
                self.sound.emit_play(SoundCategory::Jingle, arg_ev(0), None, None);
            }

            // --- Themes ---
            "SND_SaveCurrentTheme" => {
                self.sound.saved_themes.push((self.sound.current_music, self.sound.current_ambiance));
            }
            "SND_RestoreLastTheme" => {
                if let Some((music, ambiance)) = self.sound.saved_themes.pop() {
                    match music {
                        Some(m) => {
                            self.sound.emit_play(SoundCategory::Music, m, None, None);
                        }
                        None => {
                            self.sound.music_playing = false;
                            if let Some(ev) = self.sound.current_music.take() {
                                self.sound.active_events.remove(&ev);
                            }
                            self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Music));
                        }
                    }
                    match ambiance {
                        Some(a) => {
                            self.sound.emit_play(SoundCategory::Ambiance, a, None, None);
                        }
                        None => {
                            if let Some(ev) = self.sound.current_ambiance.take() {
                                self.sound.active_events.remove(&ev);
                            }
                            self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Ambiance));
                        }
                    }
                }
            }

            // --- Stops ---
            "SND_StopSound" => self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Sound)),
            "SND_StopVoice" | "SND_StopLipsChannel" | "SND_StopLipsChannelAuto" => {
                self.sound.voice_playing = false;
                self.sound.voice_fallback_timer = 0.0;
                if let Some(ev) = self.sound.last_voice_event.take() {
                    self.sound.active_events.remove(&ev);
                }
                self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Voice));
            }
            "SND_StopMusic" => {
                self.sound.music_playing = false;
                self.sound.music_marker_active = false;
                self.sound.music_marker_explicit = false;
                self.sound.music_markers.clear();
                if let Some(ev) = self.sound.current_music.take() {
                    self.sound.active_events.remove(&ev);
                }
                self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Music));
            }
            "SND_StopAmbiance" => {
                if let Some(ev) = self.sound.current_ambiance.take() {
                    self.sound.active_events.remove(&ev);
                }
                self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Ambiance));
            }
            "SND_StopMenuSnd" => self.sound.pending.push(SoundCommand::StopCategory(SoundCategory::Menu)),
            "SND_StopAllRequests" => {
                self.sound.voice_playing = false;
                self.sound.music_playing = false;
                self.sound.music_marker_active = false;
                self.sound.music_marker_explicit = false;
                self.sound.music_markers.clear();
                self.sound.voice_fallback_timer = 0.0;
                self.sound.current_music = None;
                self.sound.current_ambiance = None;
                self.sound.last_voice_event = None;
                self.sound.active_events.clear();
                self.sound.active_handles.clear();
                self.sound.pending.push(SoundCommand::StopAll);
            }

            // --- Volumes ---
            "SND_SetVolumeSound" => self.sound.set_volume(SoundCategory::Sound, arg_i(0), 0.0),
            "SND_SetVolumeVoice" => self.sound.set_volume(SoundCategory::Voice, arg_i(0), 0.0),
            "SND_SetVolumeMusic" => self.sound.set_volume(SoundCategory::Music, arg_i(0), 0.0),
            "SND_SetVolumeAmbiance" => self.sound.set_volume(SoundCategory::Ambiance, arg_i(0), 0.0),
            "SND_SetVolumeMenuSnd" => self.sound.set_volume(SoundCategory::Menu, arg_i(0), 0.0),
            "SND_ChangeVolumeSound" => self.sound.set_volume(SoundCategory::Sound, arg_i(0), arg_f(1)),
            "SND_ChangeVolumeVoice" | "SND_ChangeVolumeIdVoice" => {
                self.sound.set_volume(SoundCategory::Voice, arg_i(0), arg_f(1));
            }
            "SND_ChangeVolumeMusic" | "SND_ChangeVolumeIdMusic" => {
                self.sound.set_volume(SoundCategory::Music, arg_i(0), arg_f(1));
            }
            "SND_ChangeVolumeAmbiance" | "SND_ChangeVolumeIdAmbiance" => {
                self.sound.set_volume(SoundCategory::Ambiance, arg_i(0), arg_f(1));
            }
            "SND_ChangeVolumeMenuSnd" => self.sound.set_volume(SoundCategory::Menu, arg_i(0), arg_f(1)),

            // --- Pause / Resume ---
            "SND_PauseSound" => self.sound.set_paused(Some(SoundCategory::Sound), true),
            "SND_PauseVoice" => self.sound.set_paused(Some(SoundCategory::Voice), true),
            "SND_PauseMusic" => self.sound.set_paused(Some(SoundCategory::Music), true),
            "SND_PauseAmbiance" => self.sound.set_paused(Some(SoundCategory::Ambiance), true),
            "SND_PauseMenuSound" => self.sound.set_paused(Some(SoundCategory::Menu), true),
            "SND_PauseAllRequests" => self.sound.set_paused(None, true),
            "SND_ResumeSound" => self.sound.set_paused(Some(SoundCategory::Sound), false),
            "SND_ResumeVoice" => self.sound.set_paused(Some(SoundCategory::Voice), false),
            "SND_ResumeMusic" => self.sound.set_paused(Some(SoundCategory::Music), false),
            "SND_ResumeAmbiance" => self.sound.set_paused(Some(SoundCategory::Ambiance), false),
            "SND_ResumeMenuSound" => self.sound.set_paused(Some(SoundCategory::Menu), false),
            "SND_ResumeAllRequests" => self.sound.set_paused(None, false),

            // --- Configuration & misc ---
            "SND_SetRollOffDistances" => {
                let near = arg_f(0).max(0.1);
                let far = arg_f(1).max(near + 0.1);
                self.sound.rolloff = (near, far);
            }
            "SND_SetDefaultRollOffDistances" => {
                self.sound.rolloff = DEFAULT_ROLLOFF;
            }
            "SND_SetPrevMusicFadeOut" => {
                let secs = arg_f(0).max(0.0);
                self.sound.prev_music_fade_out = secs;
                self.sound.pending.push(SoundCommand::SetPrevMusicFadeOut(secs));
            }
            "SND_SetDopplerEffect" => self.sound.doppler = arg_i(0) != 0,
            "SND_SetInStereoMode" => {
                let st = arg_i(0) != 0;
                self.sound.stereo = st;
                self.sound.pending.push(SoundCommand::SetStereo(st));
            }
            "SND_SetMicroActivation" => self.sound.micro_active = arg_i(0) != 0,
            "SND_SetMechaSoundCharacter" => self.sound.mecha_actor = self.arg_actor(args, 0),
            "SND_SetSemaphoreCapacity" => {
                self.sound.semaphores.insert(arg_i(0), arg_i(1));
            }
            "SND_KillSemaphore" => {
                self.sound.semaphores.remove(&arg_i(0));
            }
            "SND_LoadBank" => {
                if let Some(Value::Text(name)) = args.first() {
                    self.sound.pending.push(SoundCommand::LoadBank(name.to_string()));
                }
            }
            "SND_UnloadBank" => {
                if let Some(Value::Text(name)) = args.first() {
                    self.sound.pending.push(SoundCommand::UnloadBank(name.to_string()));
                }
            }
            "SND_SaveSoundEventInSlotMemory" => {
                self.sound.event_slots.insert(arg_i(0), arg_ev(1));
            }
            "SND_RestoreSoundEventInSlotMemory" => {
                if let Some(&ev) = self.sound.event_slots.get(&arg_i(0)) {
                    self.sound.emit_play(SoundCategory::Sound, ev, Some(me), pos);
                }
            }
            "SND_ResetMusicMarkerSlot" => {
                self.sound.music_markers.remove(&arg_i(0));
            }
            "SND_PS2ChangeReverb" | "SND_PS2SetReverbOn" => {}
            _ => return false,
        }
        true
    }
}
