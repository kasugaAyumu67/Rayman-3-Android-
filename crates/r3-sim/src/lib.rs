//! The simulation of a level: its characters, the scripts that drive them and
//! the clock they run by. The engine's rules (collision, physics, sound)
//! come on top of this in later steps; the scripts call into them and get a
//! neutral answer until then (see [`World::unimplemented`]).

mod builtins;
pub mod camera;
pub mod campaign;
pub mod cheap;
pub mod cine;
pub mod collide;
mod collider;
pub mod controls;
pub mod dynamics;
pub mod effects;
pub mod game_flow;
mod network;
mod physics;
pub mod quicksave;
mod spatial;
pub mod sound;
pub mod subanim;
mod interp;
mod value;
mod world;
mod hit_points;
mod search;
pub mod zones;

#[cfg(test)]
mod tests;

pub use camera::{CameraParams, CameraState, RazorFlyMode, ShockRocketState, TurretReticle};
pub use cheap::{CheapAura, CheapCharacter, CheapList};
pub use cine::CinePlayer;
pub use collider::Collider;
pub use controls::Controls;
pub use effects::{BossBubbleShield, CineComboHud, Effects, HudSprite, LightningRing, ParticleEffect, ScorePopup, ShockwaveBlast, SuitBeacon, VolumetricFx, VolumetricFxKind};
pub use game_flow::{GameFlow, HudSnapshot, HudText, MenuRequest, SaveState, TextAlign, VideoRequest};
pub use sound::{SoundCategory, SoundCommand, SoundState};
pub use subanim::{SubAnim, SubAnimInfo};
pub use value::Value;
pub use world::{apply_channel_overrides, apply_channel_overrides_into, Actor, ActorId, ActorInit, BlendFrom, ChannelOverride, Cheats, CineAnimOverride, Clock, Input, InternalLight, MindState, PadReading, Parts, Spo, SpoInit, StateInfo, Waypoint, Way, World};
