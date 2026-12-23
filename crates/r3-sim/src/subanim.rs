//! Sub-animations: animations a character plays over its state's, on some
//! of its channels (see [`r3_data::level::character::SubAnimation`]).
//! Rayman's shot is made of them: his fist winds up (`StartSubAnim(7, 0,
//! 1)`), and when that is near its end the scripts throw it or, the button
//! still held, charge it (a looping one) until it is let go.
//!
//! As the engine keeps them (read from its code): each character has a list
//! of the ones playing, each with the time it started, the frame it started
//! at, whether it ends at its end (else it loops), and 32 bits the scripts
//! write and test.
//!
//! - `StartSubAnim(n, a, once)`, `...WithFrame(n, a, once, frame)`,
//!   `...Smooth(n, a, once, frames)`, `...SmoothWithFrame(n, a, once,
//!   frame)` (3 frames): starts sub-animation `n` of the family, or starts
//!   it again if it plays. The smooth ones blend in over that many frames.
//!   What `a` is for is not known; it is kept.
//! - `StopSubAnim(n)` ends it now; `EndSubAnim(n)` lets it end at its end.
//! - `WriteCBSubAnim(n, bit, on)` and `TestCBSubAnim(n, bit)`: the bits.
//! - `IsInSubAnim(n)`: it plays.
//! - `IsSubAnimPlaying(n)`: despite the name, it does *not* play (any more):
//!   the engine's condition is the opposite of `IsInSubAnim`, and Rayman's
//!   scripts use it that way ("the wind-up is near its end or over").
//! - `IsSubAnimNearEnd(n)`: it plays and comes to its end by the next tick:
//!   the time since it started, plus the last tick's, times its speed, is
//!   past its length.

use std::sync::Arc;

use r3_data::level::character::AnimEvent;

use crate::value::Value;
use crate::world::{ActorId, World};

/// What the engine knows of a family's sub-animation.
#[derive(Debug, Clone, PartialEq)]
pub struct SubAnimInfo {
    /// The bank and the animation in it.
    pub animation: (usize, u16),
    pub frames: f32,
    /// Frames a second.
    pub speed: f32,
    /// Frame events (user events and sounds) fired while this sub-animation plays.
    pub events: Arc<[AnimEvent]>,
}

/// A sub-animation that plays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubAnim {
    /// Its place in the family's list.
    pub index: u32,
    pub frame: f32,
    /// Seconds since it started.
    pub elapsed: f32,
    pub start_frame: f32,
    /// It ends at its end (else it loops).
    pub once: bool,
    /// Frames over which it blends in (0: at once).
    pub smooth: f32,
    pub a: bool,
    /// What `WriteCBSubAnim` wrote.
    pub bits: u32,
    /// Completed loop count (for sound event repeat intervals).
    pub cycle: u32,
}

impl World {
    /// The sub-animations of an actor's family.
    pub(crate) fn sub_infos(&self, a: ActorId) -> Option<&Arc<[SubAnimInfo]>> {
        self.sub_animations.get(self.actors[a].family.as_deref()?)
    }

    fn sub_info(&self, a: ActorId, index: u32) -> Option<&SubAnimInfo> {
        self.sub_infos(a)?.get(index as usize)
    }

    /// Fires on-enter (`enter = true`) or on-exit (`enter = false`) sound events
    /// attached to sub-animation `index` of actor `a`'s family (e.g.
    /// `Play_RFb_FistLoaded01` looping charge hum on enter, and
    /// `Stop_RFr_FistLoading01` / `Stop_RFb_FistLoaded01` on exit).
    pub(crate) fn emit_sub_anim_edge_sounds(&mut self, a: ActorId, index: u32, enter: bool) {
        let events: Vec<(u32, i16)> = self
            .sub_info(a, index)
            .map(|info| {
                info.events
                    .iter()
                    .filter(|e| if enter { e.is_on_enter() } else { e.is_on_exit() })
                    .filter_map(|e| e.sound_event().map(|code| (code, e.channel)))
                    .collect()
            })
            .unwrap_or_default();
        for (code, channel) in events {
            self.emit_anim_sound(a, code, channel);
        }
    }

    /// Stops all active sub-animations on `a`, emitting their on-exit sound
    /// events so looping or charging sub-animation sounds never linger.
    pub(crate) fn clear_sub_animations(&mut self, a: ActorId) {
        let indices: Vec<u32> = self.actors[a].sub_anims.drain(..).map(|s| s.index).collect();
        for idx in indices {
            self.emit_sub_anim_edge_sounds(a, idx, false);
        }
    }

    /// Moves an actor's sub-animations on by `dt` seconds; fires any user
    /// events and sound events whose frames were crossed, and stops one-shot
    /// sub-animations that reached their end.
    pub(crate) fn advance_sub_animations(&mut self, a: ActorId, dt: f32) {
        if self.actors[a].sub_anims.is_empty() {
            return;
        }
        let infos = self.sub_infos(a).cloned();
        let mut sub_sounds: Vec<(u32, i16)> = Vec::new();
        let mut ended_indices: Vec<u32> = Vec::new();
        let actor = &mut self.actors[a];
        actor.sub_anims.retain_mut(|s| {
            let Some(info) = infos.as_ref().and_then(|i| i.get(s.index as usize)) else { return false };
            let from = s.frame;
            s.elapsed += dt;
            let to = s.start_frame + s.elapsed * info.speed;
            let wrapped = to >= info.frames && !s.once;
            if !info.events.is_empty() {
                let cycle = s.cycle;
                for e in info.events.iter() {
                    let f = e.frame as f32;
                    let passed = (from <= f && f < to.min(info.frames)) || (wrapped && f < to - info.frames);
                    if passed {
                        if let Some(n) = e.user_event() {
                            actor.user_events |= 1 << n;
                            actor.user_event_channels[n as usize] = e.channel;
                        }
                        if !e.is_on_exit() && !e.is_on_enter() {
                            if let Some(code) = e.sound_event() {
                                let interval = e.repeat_interval();
                                if interval <= 1 || cycle % interval == 0 {
                                    sub_sounds.push((code, e.channel));
                                }
                            }
                        }
                    }
                }
            }
            if to >= info.frames {
                if s.once {
                    ended_indices.push(s.index);
                    return false;
                }
                // a new round from its first frame, so that an `EndSubAnim`
                // ends it at the end of the round and not at once
                s.frame = to % info.frames.max(1.0);
                s.start_frame = 0.0;
                s.elapsed = if info.speed > 0.0 { s.frame / info.speed } else { 0.0 };
                s.cycle = s.cycle.wrapping_add(1);
            } else {
                s.frame = to;
            }
            true
        });
        for (event_id, channel) in sub_sounds {
            self.emit_anim_sound(a, event_id, channel);
        }
        for idx in ended_indices {
            self.emit_sub_anim_edge_sounds(a, idx, false);
        }
    }

    /// What an actor's sub-animations show: (animation in the bank, frame,
    /// how far blended in), in the order they started, `extra` seconds on
    /// from the last step.
    pub fn display_sub_animations(&self, a: ActorId, extra: f32) -> Vec<(u16, f32, f32)> {
        let mut out = Vec::new();
        self.display_sub_animations_into(a, extra, &mut out);
        out
    }

    /// Zero-allocation counterpart of [`Self::display_sub_animations`].
    pub fn display_sub_animations_into(&self, a: ActorId, extra: f32, out: &mut Vec<(u16, f32, f32)>) {
        out.clear();
        let actor = &self.actors[a];
        if actor.sub_anims.is_empty() {
            return;
        }
        for s in &actor.sub_anims {
            if let Some(info) = self.sub_info(a, s.index) {
                let frame = (s.frame + extra * info.speed).min(info.frames - 0.001).max(0.0);
                let played = (s.elapsed + extra) * info.speed;
                let weight = if s.smooth > 0.0 { (played / s.smooth).min(1.0) } else { 1.0 };
                out.push((info.animation.1, frame, weight));
            }
        }
    }

    pub(crate) fn sub_anim_condition(&self, name: &str, args: &[Value], me: ActorId) -> Option<bool> {
        let index = |i: usize| args.get(i).map(|v| v.int()).and_then(|n| u32::try_from(n).ok());
        let playing = |n: Option<u32>| n.and_then(|n| self.actors[me].sub_anims.iter().find(|s| s.index == n));
        Some(match name {
            "IsInSubAnim" => playing(index(0)).is_some(),
            "IsSubAnimPlaying" => playing(index(0)).is_none(),
            "IsSubAnimNearEnd" => match (playing(index(0)), index(0).and_then(|n| self.sub_info(me, n))) {
                (Some(s), Some(info)) => (s.elapsed + self.clock.delta_ms as f32 / 1000.0) * info.speed > info.frames,
                _ => false,
            },
            "TestCBSubAnim" => {
                let bit = index(1).filter(|b| *b < 32);
                playing(index(0)).zip(bit).is_some_and(|(s, b)| s.bits & (1 << b) != 0)
            }
            _ => return None,
        })
    }

    /// The sub-animation procedures; `false` for another procedure.
    pub(crate) fn sub_anim_procedure(&mut self, name: &str, args: &[Value], me: ActorId) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        let Some(index) = u32::try_from(arg(0).int()).ok() else {
            return matches!(name, "StartSubAnim" | "StartSubAnimWithFrame" | "StartSubAnimSmooth" | "StartSubAnimSmoothWithFrame" | "StopSubAnim" | "EndSubAnim" | "WriteCBSubAnim");
        };
        let (frame, smooth) = match name {
            "StartSubAnim" => (0.0, 0.0),
            "StartSubAnimWithFrame" => (arg(3).float(), 0.0),
            "StartSubAnimSmooth" => (0.0, arg(3).float()),
            "StartSubAnimSmoothWithFrame" => (arg(3).float(), 3.0),
            "StopSubAnim" => {
                let before = self.actors[me].sub_anims.len();
                self.actors[me].sub_anims.retain(|s| s.index != index);
                if self.actors[me].sub_anims.len() != before {
                    self.emit_sub_anim_edge_sounds(me, index, false);
                }
                return true;
            }
            "EndSubAnim" => {
                if let Some(s) = self.actors[me].sub_anims.iter_mut().find(|s| s.index == index) {
                    s.once = true;
                }
                return true;
            }
            "WriteCBSubAnim" => {
                let (bit, on) = (arg(1).int(), arg(2).truthy());
                if let (Ok(bit @ 0..=31), Some(s)) = (u32::try_from(bit), self.actors[me].sub_anims.iter_mut().find(|s| s.index == index)) {
                    if on {
                        s.bits |= 1 << bit;
                    } else {
                        s.bits &= !(1 << bit);
                    }
                }
                return true;
            }
            _ => return false,
        };
        let Some(info) = self.sub_info(me, index) else { return true };
        let start_frame = frame.clamp(0.0, (info.frames - 1.0).max(0.0));
        let started = SubAnim { index, frame: start_frame, elapsed: 0.0, start_frame, once: arg(2).truthy(), smooth: smooth.max(0.0), a: arg(1).truthy(), bits: 0, cycle: 0 };
        let list = &mut self.actors[me].sub_anims;
        let restarted = match list.iter_mut().find(|s| s.index == index) {
            // started again: from the frame given, keeping its bits
            Some(s) => {
                *s = SubAnim { bits: s.bits, ..started };
                true
            }
            None => {
                list.push(started);
                false
            }
        };
        if restarted {
            self.emit_sub_anim_edge_sounds(me, index, false);
        }
        self.emit_sub_anim_edge_sounds(me, index, true);
        true
    }
}
