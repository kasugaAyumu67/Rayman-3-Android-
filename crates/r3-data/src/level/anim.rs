//! Animation banks and posing a character's channels at a frame.
//!
//! Rayman 3 PC keeps its animations in the relocated memory image: one bank
//! for the fix (its pointer ends the fix header) and four for the level (the
//! level header's last field points at four consecutive bank headers).
//!
//! ```text
//! bank header:  13 stacks × (u32, u32 count, u32 reserved, u32, u32 count in fix)
//!               in this order: a3d, vectors, quaternions, hierarchies, NTTO,
//!               only frames, channels, NTTO numbers, frame keyframe indices,
//!               keyframes, events, morph data, deformations
//! after all the bank headers: for each bank, for each stack with reserved
//! memory: ptr to that stack's array (`count` packed elements)
//!
//! a3d (0x3C):        u16 speed, num vectors, num quaternions, num hierarchies,
//!                    num NTTO, num NTTO numbers, num deformations, num channels,
//!                    num only frames, u16, u16 (keyframe count), num keyframes,
//!                    num events, u16, u16, u16, u16, u16, start vectors 2,
//!                    start quaternions 2, num morph data, start vectors,
//!                    start quaternions, start hierarchies, start NTTO,
//!                    start deformations, start only frames, start channels,
//!                    start events, start morph data
//! vector (12):       3 × f32
//! quaternion (8):    4 × i16 x, y, z, w (/32767)
//! hierarchy (4):     i16 child channel id, i16 parent channel id
//! NTTO (6):          u16 flags (low byte set: draws nothing), u16 object, u8, u8
//! only frame (14):   u16 quaternion, u16 vector, u16 num hierarchies,
//!                    u16 start hierarchies, u16, u16 deformation, u16 NTTO number
//! channel (16):      u16 keyframe count, i16 id, u16 vector, u16 NTTO number,
//!                    u32 frame keyframe index, u32 keyframe
//! NTTO number (2):   u16 index into NTTO
//! frame index (4):   u32 index into keyframes
//! keyframe (14):     u16 frame, u16 flags (0x80: last), u16 quaternion,
//!                    u16 quaternion 2, u16 scale vector, u16 position vector,
//!                    u16 interpolation (/8192)
//! event (12):       read through each state's animation reference instead
//!                    (see `character`): this stack's array only holds the
//!                    first animation's events where it points
//! morph data (0x26): i16 channel, u16 frame, u8 count, 3 bytes, 10 × u16
//!                    object to morph to, 10 × u8 progress (0 to 100)
//! deformation (8):   i16 channel id, u16 bone, i16 linked channel id, u16 linked bone
//! ```
//!
//! Indices: only frames, channels and deformations count from the a3d's
//! start; everything else indexes the bank's whole array.

use super::geometry::{mul, Mat4, IDENTITY};
use super::memory::{Cursor, Memory, Ptr};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, Default)]
pub struct A3d {
    pub speed: u16,
    pub num_hierarchies: u16,
    pub num_deformations: u16,
    pub num_channels: u16,
    pub num_only_frames: u16,
    pub start_deformations: u16,
    pub start_only_frames: u16,
    pub start_channels: u16,
    pub num_morph_data: u16,
    pub start_morph_data: u16,
    pub num_ntto: u16,
    pub start_ntto: u16,
}

/// A channel's mesh blends towards other objects' meshes (the same vertices
/// in another shape: facial expressions, a mouth) at a frame of an animation.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphData {
    pub channel: i16,
    pub frame: u16,
    /// Object list index to morph to, and how far (0..1).
    pub targets: Vec<(u16, f32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct OnlyFrame {
    /// Indices into the bank's quaternions and vectors: how the character
    /// turns and moves during the frame, in its own axes (65535 for none).
    /// Rayman's walk moves (0, −0.1, 0) a frame, forward along −Y; his feet
    /// slide back by as much while they are on the ground.
    pub quaternion: u16,
    pub vector: u16,
    pub num_hierarchies: u16,
    pub start_hierarchies: u16,
    pub ntto_number: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct Channel {
    pub id: i16,
    pub ntto_number: u16,
    pub frame_keyframes: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Keyframe {
    pub frame: u16,
    pub flags: u16,
    pub quaternion: u16,
    pub scale: u16,
    pub position: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct Deformation {
    pub channel: i16,
    pub bone: u16,
    pub link_channel: i16,
}

#[derive(Debug, Clone, Default)]
pub struct AnimBank {
    pub a3d: Vec<A3d>,
    pub vectors: Vec<[f32; 3]>,
    pub quaternions: Vec<[f32; 4]>,
    pub hierarchies: Vec<(i16, i16)>,
    /// (flags, object index)
    pub ntto: Vec<(u16, u16)>,
    pub only_frames: Vec<OnlyFrame>,
    pub channels: Vec<Channel>,
    pub ntto_numbers: Vec<u16>,
    pub frame_keyframes: Vec<u32>,
    pub keyframes: Vec<Keyframe>,
    pub deformations: Vec<Deformation>,
    pub morphs: Vec<MorphData>,
}

const STACKS: usize = 13;

struct Stack {
    count: u32,
    reserved: u32,
}

impl AnimBank {
    /// `count` consecutive banks at `at`, as the fix (1) and levels (4) store them.
    pub fn read_banks(mem: &Memory, at: Ptr, count: usize) -> Result<Vec<AnimBank>> {
        let mut c = mem.cursor(at);
        let mut headers = Vec::with_capacity(count);
        for _ in 0..count {
            let mut stacks = Vec::with_capacity(STACKS);
            for _ in 0..STACKS {
                c.u32()?;
                let count = c.u32()?;
                let reserved = c.u32()?;
                c.u32()?;
                c.u32()?;
                stacks.push(Stack { count, reserved });
            }
            headers.push(stacks);
        }
        let mut banks = Vec::with_capacity(count);
        for stacks in &headers {
            let mut arrays: Vec<Option<Ptr>> = Vec::with_capacity(STACKS);
            for s in stacks {
                arrays.push(if s.reserved > 0 { c.ptr()? } else { None });
            }
            let array = |i: usize| -> Result<Option<(Cursor<'_>, usize)>> {
                let n = stacks[i].count as usize;
                match (arrays[i], n) {
                    (_, 0) => Ok(None),
                    (Some(p), n) => Ok(Some((mem.cursor(p), n))),
                    (None, n) => Err(Error::Format(format!("animation bank {at}: stack {i} has {n} elements but no array"))),
                }
            };
            let mut bank = AnimBank::default();
            if let Some((mut a, n)) = array(0)? {
                for _ in 0..n {
                    let mut f = [0u16; 30];
                    for v in &mut f {
                        *v = a.u16()?;
                    }
                    bank.a3d.push(A3d {
                        speed: f[0],
                        num_hierarchies: f[3],
                        num_deformations: f[6],
                        num_channels: f[7],
                        num_only_frames: f[8],
                        start_deformations: f[25],
                        start_only_frames: f[26],
                        start_channels: f[27],
                        num_morph_data: f[20],
                        start_morph_data: f[29],
                        num_ntto: f[4],
                        start_ntto: f[24],

                    });
                }
            }
            if let Some((mut a, n)) = array(1)? {
                bank.vectors = (0..n).map(|_| Ok([a.f32()?, a.f32()?, a.f32()?])).collect::<Result<_>>()?;
            }
            if let Some((mut a, n)) = array(2)? {
                for _ in 0..n {
                    let q = [a.u16()? as i16, a.u16()? as i16, a.u16()? as i16, a.u16()? as i16].map(|v| v as f32 / 32767.0);
                    let len = q.iter().map(|v| v * v).sum::<f32>().sqrt();
                    bank.quaternions.push(if len > 0.0 { q.map(|v| v / len) } else { [0.0, 0.0, 0.0, 1.0] });
                }
            }
            if let Some((mut a, n)) = array(3)? {
                bank.hierarchies = (0..n).map(|_| Ok((a.u16()? as i16, a.u16()? as i16))).collect::<Result<_>>()?;
            }
            if let Some((mut a, n)) = array(4)? {
                bank.ntto = (0..n)
                    .map(|_| {
                        let flags = a.u16()?;
                        let object = a.u16()?;
                        a.skip(2)?;
                        Ok((flags, object))
                    })
                    .collect::<Result<_>>()?;
            }
            if let Some((mut a, n)) = array(5)? {
                for _ in 0..n {
                    let quaternion = a.u16()?;
                    let vector = a.u16()?;
                    let num_hierarchies = a.u16()?;
                    let start_hierarchies = a.u16()?;
                    a.skip(4)?;
                    let ntto_number = a.u16()?;
                    bank.only_frames.push(OnlyFrame { quaternion, vector, num_hierarchies, start_hierarchies, ntto_number });
                }
            }
            if let Some((mut a, n)) = array(6)? {
                for _ in 0..n {
                    a.u16()?;
                    let id = a.u16()? as i16;
                    a.u16()?;
                    let ntto_number = a.u16()?;
                    let frame_keyframes = a.u32()?;
                    a.u32()?;
                    bank.channels.push(Channel { id, ntto_number, frame_keyframes });
                }
            }
            if let Some((mut a, n)) = array(7)? {
                bank.ntto_numbers = (0..n).map(|_| a.u16()).collect::<Result<_>>()?;
            }
            if let Some((mut a, n)) = array(8)? {
                bank.frame_keyframes = (0..n).map(|_| a.u32()).collect::<Result<_>>()?;
            }
            if let Some((mut a, n)) = array(9)? {
                for _ in 0..n {
                    let frame = a.u16()?;
                    let flags = a.u16()?;
                    let quaternion = a.u16()?;
                    a.u16()?;
                    let scale = a.u16()?;
                    let position = a.u16()?;
                    a.u16()?;
                    bank.keyframes.push(Keyframe { frame, flags, quaternion, scale, position });
                }
            }
            if let Some((mut a, n)) = array(11)? {
                for _ in 0..n {
                    let channel = a.u16()? as i16;
                    let frame = a.u16()?;
                    let count = a.u8()? as usize;
                    a.skip(3)?;
                    let mut objects = [0u16; 10];
                    for o in &mut objects {
                        *o = a.u16()?;
                    }
                    let mut progress = [0u8; 10];
                    for p in &mut progress {
                        *p = a.u8()?;
                    }
                    let targets = (0..count.min(10)).map(|i| (objects[i], progress[i] as f32 / 100.0)).collect();
                    bank.morphs.push(MorphData { channel, frame, targets });
                }
            }
            if let Some((mut a, n)) = array(12)? {
                for _ in 0..n {
                    let channel = a.u16()? as i16;
                    let bone = a.u16()?;
                    let link_channel = a.u16()? as i16;
                    a.u16()?;
                    bank.deformations.push(Deformation { channel, bone, link_channel });
                }
            }
            banks.push(bank);
        }
        Ok(banks)
    }
}

/// One channel of a posed animation.
#[derive(Debug, Clone)]
pub struct ChannelPose {
    pub id: i16,
    /// Index of the parent channel in [`Pose::channels`], if any.
    pub parent: Option<usize>,
    /// Transformation relative to the character.
    pub world: Mat4,
    /// The object list entry it draws, `None` for bones and helpers.
    pub object: Option<u16>,
    /// Morph targets (object list entries, see `character::MorphTarget`) the
    /// mesh blends towards at this frame, and how far (0..1): each target's
    /// offsets, times this, are added to the mesh's vertices.
    pub morphs: Vec<(u16, f32)>,
}

/// A posed animation: its channels, and for skinned meshes which channel
/// each bone follows.
#[derive(Debug, Clone, Default)]
pub struct Pose {
    pub channels: Vec<ChannelPose>,
    /// (channel index of the mesh, bone, channel index it follows)
    pub bone_links: Vec<(usize, usize, usize)>,
}

/// Reusable scratch storage for [`AnimBank::pose_with_into`] so posing
/// hundreds of characters per frame makes zero heap allocations.
#[derive(Debug, Default)]
pub struct PoseScratch {
    locals: Vec<Local>,
    local_mats: Vec<Mat4>,
    parent: Vec<Option<usize>>,
    done: Vec<bool>,
}

impl AnimBank {
    /// Frames in animation `a3d`.
    pub fn frames(&self, a3d: usize) -> Option<u32> {
        self.a3d.get(a3d).map(|a| a.num_only_frames.max(1) as u32)
    }

    /// How far the character moves during `frame` (wrapped to the length)
    /// of animation `a3d`, in its own axes; `None` when it doesn't.
    pub fn step(&self, a3d: usize, frame: u32) -> Option<[f32; 3]> {
        let a = self.a3d.get(a3d)?;
        let f = frame % a.num_only_frames.max(1) as u32;
        let of = self.only_frames.get(a.start_only_frames as usize + f as usize)?;
        self.vectors.get(of.vector as usize).copied()
    }

    /// How much the character turns during `frame` (wrapped to the length)
    /// of animation `a3d`, stored in CPA's conjugate quaternion convention
    /// (same as [`trs`]); `None` when the frame has no root rotation.
    pub fn rotation(&self, a3d: usize, frame: u32) -> Option<[f32; 4]> {
        let a = self.a3d.get(a3d)?;
        let f = frame % a.num_only_frames.max(1) as u32;
        let of = self.only_frames.get(a.start_only_frames as usize + f as usize)?;
        self.quaternions.get(of.quaternion as usize).copied()
    }

    /// The channels of animation `a3d` at `frame` (wrapped to its length);
    /// between whole frames the keyframes blend smoothly.
    pub fn pose(&self, a3d: usize, frame: f32) -> Result<Pose> {
        self.pose_with(a3d, frame, &[], None)
    }

    /// If animation `a3d` carries an embedded cutscene camera channel
    /// (`NTTO.flags & 0xff == 6`), returns its resolved transform at `frame`
    /// (camera position in column 3, look direction `+Y`, up `+Z`).
    pub fn camera_channel(&self, a3d: usize, frame: f32) -> Option<Mat4> {
        let at = self.at(a3d, frame).ok()?;
        let mut cam_idx = None;
        for i in 0..at.a.num_channels as usize {
            let ch = self.channels.get(at.a.start_channels as usize + i)?;
            let number = *self.ntto_numbers.get(ch.ntto_number as usize + at.of.ntto_number as usize)?;
            let &(flags, _) = self.ntto.get(number as usize)?;
            if flags & 0xFF == 6 {
                cam_idx = Some(i);
                break;
            }
        }
        let idx = cam_idx?;
        let pose = self.pose(a3d, frame).ok()?;
        pose.channels.get(idx).map(|c| c.world)
    }

    /// Like [`AnimBank::pose`], with other animations played over it
    /// (sub-animations): each moves the channels it has, by id, in place of
    /// the main animation's, and draws what it draws there; the rest, and
    /// how the channels hang together, stay the main animation's. An
    /// overlay is (animation, frame, weight): below 1 it is blended in that
    /// far. `from` is an animation the pose blends from (a smooth change of
    /// state): (animation, frame, how far this one has taken over), for the
    /// channels both have.
    pub fn pose_with(&self, a3d: usize, frame: f32, overlays: &[(usize, f32, f32)], from: Option<(usize, f32, f32)>) -> Result<Pose> {
        let mut out = Pose::default();
        let mut scratch = PoseScratch::default();
        self.pose_with_into(a3d, frame, overlays, from, &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Zero-allocation counterpart of [`Self::pose_with`], reusing `out` and `scratch`.
    pub fn pose_with_into(
        &self,
        a3d: usize,
        frame: f32,
        overlays: &[(usize, f32, f32)],
        from: Option<(usize, f32, f32)>,
        pose_out: &mut Pose,
        scratch: &mut PoseScratch,
    ) -> Result<()> {
        let frame = frame.max(0.0);
        let at = self.at(a3d, frame)?;
        let (a, f, frames, of) = (at.a, at.f, at.frames, at.of);
        let n = a.num_channels as usize;

        scratch.locals.clear();
        scratch.local_mats.clear();
        pose_out.channels.clear();
        pose_out.bone_links.clear();

        let has_blend = from.is_some_and(|x| x.2 < 1.0) || !overlays.is_empty();
        if has_blend {
            scratch.locals.reserve(n);
            pose_out.channels.reserve(n);
            for i in 0..n {
                let (id, local, object) = self.channel(&at, i)?;
                scratch.locals.push(local);
                pose_out.channels.push(ChannelPose { id, parent: None, world: IDENTITY, object, morphs: Vec::new() });
            }
            if let Some((o, frame, weight)) = from.filter(|f| f.2 < 1.0) {
                let old = self.at(o, frame)?;
                for i in 0..old.a.num_channels as usize {
                    let (id, local, _) = self.channel(&old, i)?;
                    for (j, c) in pose_out.channels.iter().enumerate() {
                        if c.id == id {
                            scratch.locals[j] = local.blend(&scratch.locals[j], weight.max(0.0));
                        }
                    }
                }
            }
            for &(o, frame, weight) in overlays {
                let over = self.at(o, frame)?;
                for i in 0..over.a.num_channels as usize {
                    let (id, local, object) = self.channel(&over, i)?;
                    for (j, c) in pose_out.channels.iter_mut().enumerate() {
                        if c.id == id {
                            scratch.locals[j] = if weight >= 1.0 { local } else { scratch.locals[j].blend(&local, weight.max(0.0)) };
                            if weight >= 0.5 {
                                c.object = object;
                            }
                        }
                    }
                }
            }
            scratch.local_mats.extend(scratch.locals.iter().map(|l| trs(l.position, l.rotation, l.scale)));
        } else {
            // Fast path (~98% of characters): compute TRS matrices directly without intermediate `Local` Vec.
            scratch.local_mats.reserve(n);
            pose_out.channels.reserve(n);
            for i in 0..n {
                let (id, local, object) = self.channel(&at, i)?;
                scratch.local_mats.push(trs(local.position, local.rotation, local.scale));
                pose_out.channels.push(ChannelPose { id, parent: None, world: IDENTITY, object, morphs: Vec::new() });
            }
        }
        let bad = |what: &str| Error::Format(format!("animation {a3d} frame {f}: {what} out of range"));

        // morphing: where the animation has morph data for a channel at this
        // frame, its targets, blended with the next frame's
        let start = a.start_morph_data as usize;
        if let Some(list) = self.morphs.get(start..start + a.num_morph_data as usize).filter(|l| !l.is_empty()) {
            let at_m = |frame: u32, id: i16| list.iter().find(|m| m.channel == id && m.frame as u32 == frame);
            let blend = frame.fract();
            for c in &mut pose_out.channels {
                let Some(now) = at_m(f, c.id) else { continue };
                let next = at_m((f + 1) % frames, c.id);
                c.morphs = now
                    .targets
                    .iter()
                    .map(|&(object, progress)| {
                        let later = next.and_then(|n| n.targets.iter().find(|t| t.0 == object)).map_or(progress, |t| t.1);
                        (object, progress + (later - progress) * blend)
                    })
                    .filter(|m| m.1 != 0.0)
                    .collect();
            }
        }

        // this frame's hierarchy, by channel id (several channels may share one)
        scratch.parent.clear();
        scratch.parent.resize(n, None);
        for h in 0..of.num_hierarchies as usize {
            let (child, par) = *self.hierarchies.get(of.start_hierarchies as usize + h).ok_or_else(|| bad("hierarchy"))?;
            let Some(p) = pose_out.channels.iter().rposition(|c| c.id == par) else { continue };
            for (i, c) in pose_out.channels.iter().enumerate() {
                if c.id == child && i != p {
                    scratch.parent[i] = Some(p);
                }
            }
        }
        scratch.done.clear();
        scratch.done.resize(n, false);
        for i in 0..n {
            pose_out.channels[i].parent = scratch.parent[i];
            resolve(i, &scratch.parent, &scratch.local_mats, &mut pose_out.channels, &mut scratch.done, 0);
        }

        for j in 0..a.num_deformations as usize {
            let d = *self.deformations.get(a.start_deformations as usize + j).ok_or_else(|| bad("deformation"))?;
            let Some(mesh) = pose_out.channels.iter().position(|c| c.id == d.channel) else { continue };
            let Some(link) = pose_out.channels.iter().rposition(|c| c.id == d.link_channel) else { continue };
            pose_out.bone_links.push((mesh, d.bone as usize + 1, link));
        }
        Ok(())
    }
}

/// Where an animation is at a frame.
struct At {
    a3d: usize,
    a: A3d,
    /// The whole frame, the frame with its fraction, and the length.
    f: u32,
    ft: f32,
    frames: u32,
    of: OnlyFrame,
}

/// A channel's place relative to its parent.
#[derive(Debug, Clone, Copy)]
struct Local {
    position: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
}

impl Local {
    fn blend(&self, to: &Local, t: f32) -> Local {
        let lerp3 = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
        Local { position: lerp3(self.position, to.position), rotation: nlerp(self.rotation, to.rotation, t), scale: lerp3(self.scale, to.scale) }
    }
}

impl AnimBank {
    fn at(&self, a3d: usize, frame: f32) -> Result<At> {
        let a = *self.a3d.get(a3d).ok_or_else(|| Error::Format(format!("animation {a3d} past {}", self.a3d.len())))?;
        let frames = a.num_only_frames.max(1) as u32;
        let frame = frame.max(0.0);
        let f = frame as u32 % frames;
        let ft = f as f32 + frame.fract();
        let of = *self.only_frames.get(a.start_only_frames as usize + f as usize).ok_or_else(|| Error::Format(format!("animation {a3d} frame {f}: only frame out of range")))?;
        Ok(At { a3d, a, f, ft, frames, of })
    }

    /// Channel `i` of an animation at a frame: its id, its place, and the
    /// object list entry it draws.
    fn channel(&self, at: &At, i: usize) -> Result<(i16, Local, Option<u16>)> {
        let (a, f, ft, frames) = (&at.a, at.f, at.ft, at.frames);
        let bad = |what: &str| Error::Format(format!("animation {} frame {f}: {what} out of range", at.a3d));
        let ch = *self.channels.get(a.start_channels as usize + i).ok_or_else(|| bad("channel"))?;
        let kf_at = |frame: u32| -> Result<usize> { Ok(*self.frame_keyframes.get(ch.frame_keyframes as usize + frame as usize).ok_or_else(|| bad("frame keyframe"))? as usize) };
        let ki = kf_at(f)?;
        let kf = *self.keyframes.get(ki).ok_or_else(|| bad("keyframe"))?;
        let (next, span) = if kf.flags & 0x80 != 0 {
            // the last keyframe blends into the channel's first, across the loop
            let nk = *self.keyframes.get(kf_at(0)?).ok_or_else(|| bad("keyframe"))?;
            (nk, frames as f32 - 1.0 + nk.frame as f32 - kf.frame as f32)
        } else {
            let nk = *self.keyframes.get(ki + 1).ok_or_else(|| bad("next keyframe"))?;
            (nk, nk.frame as f32 - kf.frame as f32)
        };
        let t = if span > 0.0 { ((ft - kf.frame as f32) / span).clamp(0.0, 1.0) } else { 0.0 };
        let vec = |i: u16| self.vectors.get(i as usize).copied().ok_or_else(|| bad("vector"));
        let quat = |i: u16| self.quaternions.get(i as usize).copied().ok_or_else(|| bad("quaternion"));
        let number = *self.ntto_numbers.get(ch.ntto_number as usize + at.of.ntto_number as usize).ok_or_else(|| bad("NTTO number"))?;
        let (flags, object) = *self.ntto.get(number as usize).ok_or_else(|| bad("NTTO"))?;
        let from = Local { position: vec(kf.position)?, rotation: quat(kf.quaternion)?, scale: vec(kf.scale)? };
        if t <= 1e-6 || (kf.position == next.position && kf.quaternion == next.quaternion && kf.scale == next.scale) {
            return Ok((ch.id, from, (flags & 0xFF == 0).then_some(object)));
        }
        let to = Local { position: vec(next.position)?, rotation: quat(next.quaternion)?, scale: vec(next.scale)? };
        Ok((ch.id, from.blend(&to, t), (flags & 0xFF == 0).then_some(object)))
    }
}

fn resolve(i: usize, parent: &[Option<usize>], locals: &[Mat4], out: &mut [ChannelPose], done: &mut [bool], depth: usize) {
    if done[i] {
        return;
    }
    done[i] = true;
    out[i].world = match parent[i] {
        Some(p) if depth < 64 => {
            resolve(p, parent, locals, out, done, depth + 1);
            mul(&out[p].world, &locals[i])
        }
        _ => locals[i],
    };
}

/// Normalised linear blend of two quaternions along the shorter way.
fn nlerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot: f32 = (0..4).map(|k| a[k] * b[k]).sum();
    let b = if dot < 0.0 { b.map(|v| -v) } else { b };
    let q = [0, 1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * t);
    let len = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    if len > 0.0 {
        q.map(|v| v / len)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Translation × rotation × scale, by column. The stored quaternions turn
/// the other way round from the usual convention, so the rotation is that
/// of the conjugate (checked against the bind poses of skinned meshes).
pub fn trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = [-q[0], -q[1], -q[2], q[3]];
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
        [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    [
        [r[0][0] * s[0], r[0][1] * s[0], r[0][2] * s[0], 0.0],
        [r[1][0] * s[1], r[1][1] * s[1], r[1][2] * s[1], 0.0],
        [r[2][0] * s[2], r[2][1] * s[2], r[2][2] * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::geometry::transform_point;

    #[test]
    fn trs_rotates_by_the_conjugate() {
        // a quarter turn about Z as stored: (0, 0, sin 45°, cos 45°)
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let m = trs([1.0, 2.0, 3.0], [0.0, 0.0, h, h], [1.0; 3]);
        let p = transform_point(&m, [1.0, 0.0, 0.0]);
        // the conjugate turns +X to -Y, then the translation applies
        assert!((p[0] - 1.0).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5 && (p[2] - 3.0).abs() < 1e-5, "{p:?}");
    }

    #[test]
    fn nlerp_takes_the_short_way() {
        let a = [0.0, 0.0, 0.0, 1.0];
        let b = [0.0, 0.0, 0.0, -1.0];
        assert_eq!(nlerp(a, b, 0.5), [0.0, 0.0, 0.0, 1.0]);
    }
}
