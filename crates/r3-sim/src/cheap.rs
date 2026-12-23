//! Cheap character lists: rows of identical pickups (gems, lums) or other
//! lightweight props managed by one generator actor without creating a full
//! actor for each item (exe 0x4c9250..0x4c9dc0, drawn at 0x51c0f0).
//!
//! Each list belongs to an owner (the caller of `CreateCheapCharacterList`,
//! or the actor set with `SetCheapCharacterListRefObj`) and holds up to 40
//! positions. The owner's current animation state and orientation (or each
//! item's own horizontal direction when option bit 3 is set) are drawn at
//! every active item's position even while the owner itself is hidden.

use glam::{Mat4, Vec3};
use r3_data::level::memory::Ptr;

use crate::value::Value;
use crate::world::{ActorId, World};

/// Maximum entries per list in the exe (`0x28` at 0x4c926e).
const MAX_ITEMS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheapCharacter {
    pub position: Vec3,
    pub direction: Vec3,
    pub active: bool,
    pub(crate) deactivated_at: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheapAura {
    pub material: Option<Ptr>,
    /// Width, height and size wobble.
    pub size: Vec3,
    pub alpha: f32,
    pub alpha_wobble: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheapList {
    pub owner: ActorId,
    pub capacity: usize,
    pub items: Vec<CheapCharacter>,
    /// Squared distance for mode bit 0 (closest item picked up).
    pub min_dist_sq: f32,
    /// Squared distance for mode bit 1 (furthest item deactivated).
    pub max_dist_sq: f32,
    /// Milliseconds before an auto-deactivated item comes back (0: never).
    pub timer_ms: u32,
    /// Bit 0: test closest <= min_dist; bit 1: test furthest >= max_dist.
    pub mode: u8,
    /// Bit mask set by `SetCheapCharacterOptions(list, bit_1based, on)`.
    /// Bit 2 (`0x4`): orient each item along its own horizontal `direction`.
    pub options: u32,
    pub closest: usize,
    pub furthest: usize,
    pub reactivated: usize,
    pub aura: Option<CheapAura>,
}

impl CheapList {
    fn new(owner: ActorId, capacity: usize) -> CheapList {
        CheapList {
            owner,
            capacity: capacity.min(MAX_ITEMS),
            items: Vec::new(),
            min_dist_sq: 1.0,
            max_dist_sq: 10.0,
            timer_ms: 0,
            mode: 1,
            options: 0,
            closest: MAX_ITEMS,
            furthest: MAX_ITEMS,
            reactivated: 0,
            aura: None,
        }
    }

    pub fn reset(&mut self) {
        self.items.clear();
        self.options = 0;
        self.aura = None;
    }

    /// World transform for drawing an item, using `owner_transform`'s scale
    /// and (unless option bit 2 overrides it with the item's direction) rotation.
    pub fn item_transform(&self, item: &CheapCharacter, owner_transform: Mat4) -> Mat4 {
        let mut m = owner_transform;
        if self.options & 0x4 != 0 {
            let dir = Vec3::new(item.direction.x, item.direction.y, 0.0).normalize_or_zero();
            if dir != Vec3::ZERO {
                let sx = m.x_axis.truncate().length();
                let sy = m.y_axis.truncate().length();
                let sz = m.z_axis.truncate().length();
                // forward is -Y, right is +X = dir x Z = (dir.y, -dir.x, 0)
                // (exe 0x51c1ae: X = (-dir.y, dir.x, 0), Y = (-dir.x, -dir.y, 0), Z = (0, 0, 1))
                m.x_axis = Vec3::new(-dir.y, dir.x, 0.0).extend(0.0) * sx;
                m.y_axis = Vec3::new(-dir.x, -dir.y, 0.0).extend(0.0) * sy;
                m.z_axis = Vec3::Z.extend(0.0) * sz;
            }
        }
        m.w_axis = item.position.extend(1.0);
        m
    }
}

impl World {
    fn cheap_list(&self, args: &[Value]) -> Option<&CheapList> {
        let id = usize::try_from(args.first()?.int()).ok()?;
        self.cheap_lists.get(id)
    }

    fn cheap_list_mut(&mut self, args: &[Value]) -> Option<&mut CheapList> {
        let id = usize::try_from(args.first()?.int()).ok()?;
        self.cheap_lists.get_mut(id)
    }

    /// Resets any cheap character lists owned by `actor` (exe 0x4ba7e5, 0x4ba897).
    pub(crate) fn reset_cheap_lists_of(&mut self, actor: ActorId) {
        for list in &mut self.cheap_lists {
            if list.owner == actor && !list.items.is_empty() {
                list.reset();
            }
        }
    }

    pub(crate) fn cheap_function(&mut self, name: &str, args: &[Value], me: ActorId) -> Option<Value> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        Some(match name {
            "CreateCheapCharacterList" => {
                let cap = arg(0).int().max(0) as usize;
                let id = self.cheap_lists.len() as i32;
                self.cheap_lists.push(CheapList::new(me, cap));
                Value::Int(id)
            }
            "TestCheapCharacterList" => {
                let Some(id) = usize::try_from(arg(0).int()).ok().filter(|&i| i < self.cheap_lists.len()) else {
                    return Some(Value::Int(0));
                };
                let Some(target) = self.arg_actor(args, 1) else {
                    return Some(Value::Int(0));
                };
                let target_pos = self.actors[target].position();
                let prev_pos = self.actors[target].prev_transform.w_axis.truncate();
                let snowsurf_wide = self.actors[target].model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case("Mic_mSnowSurf"));
                let now = self.clock.time_ms;
                let list = &mut self.cheap_lists[id];
                // 1. timer reactivation (0x4c9690): returns 1 if one item woke up
                let mut reactivated_flag = 0;
                list.reactivated = 0;
                if list.timer_ms > 0 {
                    for (i, item) in list.items.iter_mut().enumerate() {
                        if !item.active {
                            if let Some(t) = item.deactivated_at {
                                if now.saturating_sub(t) >= list.timer_ms {
                                    item.active = true;
                                    item.deactivated_at = None;
                                    list.reactivated = i;
                                    reactivated_flag = 1;
                                    break;
                                }
                            }
                        }
                    }
                }
                // 2. distance scan (0x4c9530): returns 2 if an item crossed the threshold.
                // In `mount_4x` (SnowSurf), sweep the `[prev_pos, target_pos]` motion
                // segment and widen the catch radius so the tight chase camera and
                // 32 u/s speed never cause frustrating near-misses on gem lines.
                let eff_min_sq = if snowsurf_wide { list.min_dist_sq.max(5.0 * 5.0) } else { list.min_dist_sq };
                let seg = target_pos - prev_pos;
                let seg_len_sq = seg.length_squared();
                list.closest = MAX_ITEMS;
                list.furthest = MAX_ITEMS;
                let mut min_sq = f32::MAX;
                let mut max_sq = 0.0f32;
                for (i, item) in list.items.iter().enumerate() {
                    if !item.active {
                        continue;
                    }
                    let d2 = if snowsurf_wide && seg_len_sq > 1e-6 && seg_len_sq < 400.0 {
                        let t = (item.position - prev_pos).dot(seg).clamp(0.0, seg_len_sq) / seg_len_sq;
                        item.position.distance_squared(prev_pos + seg * t)
                    } else {
                        item.position.distance_squared(target_pos)
                    };
                    if d2 <= min_sq {
                        min_sq = d2;
                        list.closest = i;
                    }
                    if d2 >= max_sq {
                        max_sq = d2;
                        list.furthest = i;
                    }
                }
                let mut hit = 0;
                if list.mode & 1 != 0 && list.closest < list.items.len() && min_sq <= eff_min_sq {
                    let i = list.closest;
                    list.items[i].active = false;
                    list.items[i].deactivated_at = Some(now);
                    hit = 2;
                } else if list.mode & 2 != 0 && list.furthest < list.items.len() && max_sq >= list.max_dist_sq {
                    let i = list.furthest;
                    list.items[i].active = false;
                    list.items[i].deactivated_at = if list.mode == 3 { None } else { Some(now) };
                    hit = 2;
                }
                Value::Int(reactivated_flag + hit)
            }
            "GetClosestCheapCharacter" => Value::Int(self.cheap_list(args).map_or(0, |l| l.closest as i32)),
            "GetFurthestCheapCharacter" => Value::Int(self.cheap_list(args).map_or(0, |l| l.furthest as i32)),
            "GetReactivateCheapCharacter" => Value::Int(self.cheap_list(args).map_or(0, |l| l.reactivated as i32)),
            _ => return None,
        })
    }

    pub(crate) fn cheap_procedure(&mut self, name: &str, args: &[Value]) -> bool {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Value::Void);
        match name {
            "SetCheapCharacterListMinDistance" => {
                let d = arg(1).float();
                if let Some(l) = self.cheap_list_mut(args) {
                    l.min_dist_sq = d * d;
                }
            }
            "SetCheapCharacterListMaxDistance" => {
                let d = arg(1).float();
                if let Some(l) = self.cheap_list_mut(args) {
                    l.max_dist_sq = d * d;
                }
            }
            "SetCheapCharacterListTimer" => {
                let ms = arg(1).int().max(0) as u32;
                if let Some(l) = self.cheap_list_mut(args) {
                    l.timer_ms = ms;
                }
            }
            "SetCheapCharacterListRefObj" => {
                if let Some(owner) = self.arg_actor(args, 1) {
                    if let Some(l) = self.cheap_list_mut(args) {
                        l.owner = owner;
                    }
                }
            }
            "SetCheapCharacterListMode" => {
                let mode = arg(1).int() as u8;
                if let Some(l) = self.cheap_list_mut(args) {
                    l.mode = mode;
                }
            }
            "SetCheapCharacterListAura" => {
                let material = arg(1).ptr();
                let size = arg(2).vector();
                let alpha = arg(3).float() / 255.0;
                let alpha_wobble = arg(4).float() / 255.0;
                if let Some(l) = self.cheap_list_mut(args) {
                    l.aura = Some(CheapAura { material, size, alpha, alpha_wobble });
                }
            }
            "SetCheapCharacterNewPos" => {
                let idx = usize::try_from(arg(1).int()).ok();
                let pos = arg(2).vector();
                if let (Some(i), Some(l)) = (idx, self.cheap_list_mut(args)) {
                    if let Some(item) = l.items.get_mut(i) {
                        item.position = pos;
                    }
                }
            }
            "SetCheapCharacterNewDir" => {
                let idx = usize::try_from(arg(1).int()).ok();
                let dir = arg(2).vector().normalize_or_zero();
                if let (Some(i), Some(l)) = (idx, self.cheap_list_mut(args)) {
                    if let Some(item) = l.items.get_mut(i) {
                        item.direction = dir;
                    }
                }
            }
            "AddCheapCharacter" => {
                let pos = arg(1).vector();
                if let Some(l) = self.cheap_list_mut(args) {
                    if l.items.len() < l.capacity {
                        l.items.push(CheapCharacter { position: pos, direction: Vec3::ZERO, active: true, deactivated_at: None });
                    }
                }
            }
            "ResetCheapCharacterList" => {
                if let Some(l) = self.cheap_list_mut(args) {
                    l.reset();
                }
            }
            "ActivateCheapCharacter" | "DesactivateCheapCharacter" => {
                let on = name == "ActivateCheapCharacter";
                let idx = usize::try_from(arg(1).int()).ok();
                if let (Some(i), Some(l)) = (idx, self.cheap_list_mut(args)) {
                    if let Some(item) = l.items.get_mut(i) {
                        item.active = on;
                    }
                }
            }
            "SetCheapCharacterOptions" => {
                let bit = arg(1).int();
                let on = arg(2).int() == 1;
                if (1..=32).contains(&bit) {
                    let mask = 1u32 << (bit - 1);
                    if let Some(l) = self.cheap_list_mut(args) {
                        if on {
                            l.options |= mask;
                        } else {
                            l.options &= !mask;
                        }
                    }
                }
            }
            _ => return false,
        }
        true
    }
}
