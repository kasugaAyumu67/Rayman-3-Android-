//! The sector environment around the camera: fog and the background colour.
//!
//! Each sector may hold a fog light. The fog of the sector the camera is in
//! applies to everything drawn, and its background colour fills the screen
//! behind the level (raymap does the same with this field).

#[cfg(test)]
use std::collections::HashSet;

use glam::Vec3;
use r3_data::level::scene::NodeId;
use r3_data::level::sector::Sector;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fog {
    pub color: [f32; 3],
    pub background: [f32; 3],
    /// Distances where the fog starts and where it reaches `blend_far`.
    pub near: f32,
    pub far: f32,
    /// Fog amount (0..1) at `near` and from `far` on.
    pub blend_near: f32,
    pub blend_far: f32,
}

/// Zero-allocation sector visibility set (O(1) bitset for NodeId < 1024, overflow fallback above).
#[derive(Default, Clone)]
pub struct VisibleSectors {
    bits: [u64; 16],
    overflow: Vec<NodeId>,
}

impl VisibleSectors {
    #[inline]
    pub fn clear(&mut self) {
        self.bits = [0; 16];
        self.overflow.clear();
    }

    #[inline]
    pub fn insert(&mut self, node: NodeId) {
        let word = node >> 6;
        if word < self.bits.len() {
            self.bits[word] |= 1u64 << (node & 63);
        } else if !self.overflow.contains(&node) {
            self.overflow.push(node);
        }
    }

    #[inline]
    pub fn contains(&self, node: NodeId) -> bool {
        let word = node >> 6;
        if word < self.bits.len() {
            (self.bits[word] & (1u64 << (node & 63))) != 0
        } else {
            self.overflow.contains(&node)
        }
    }
}

struct SectorFog {
    node: NodeId,
    lo: Vec3,
    hi: Vec3,
    center: Vec3,
    volume: f32,
    priority: u8,
    is_virtual: bool,
    graphic_sectors: Vec<NodeId>,
    fog: Option<Fog>,
}

#[derive(Default)]
pub struct Environment {
    sectors: Vec<SectorFog>,
    virtual_sectors: Vec<NodeId>,
    level_links_virtual: bool,
    fallback_fog: Option<Fog>,
}

impl Environment {
    pub fn new(sectors: &[Sector]) -> Environment {
        let sectors: Vec<SectorFog> = sectors
            .iter()
            .filter(|s| s.border.0.iter().zip(&s.border.1).all(|(lo, hi)| lo <= hi))
            .map(|s| {
                let lo = Vec3::from(s.border.0);
                let hi = Vec3::from(s.border.1);
                SectorFog {
                    node: s.node,
                    lo,
                    hi,
                    center: (lo + hi) * 0.5,
                    volume: (hi - lo).max(Vec3::ZERO).element_product(),
                    priority: s.priority,
                    is_virtual: s.is_virtual,
                    graphic_sectors: s.graphic_sectors.clone(),
                    fog: s.fog().map(|l| Fog {
                        color: [l.color[0], l.color[1], l.color[2]].map(|c| c.clamp(0.0, 1.0)),
                        background: [l.background_color[0], l.background_color[1], l.background_color[2]].map(|c| c.clamp(0.0, 1.0)),
                        near: l.near,
                        far: l.far,
                        // stored as 0..255
                        blend_near: (l.fog_blend_near / 255.0).clamp(0.0, 1.0),
                        blend_far: (l.fog_blend_far / 255.0).clamp(0.0, 1.0),
                    }),
                }
            })
            .collect();
        let virtual_sectors: Vec<NodeId> = sectors.iter().filter(|s| s.is_virtual).map(|s| s.node).collect();
        let level_links_virtual = sectors.iter().any(|s| {
            !s.is_virtual && s.graphic_sectors.iter().any(|g| virtual_sectors.contains(g))
        });
        let fallback_fog = sectors
            .iter()
            .filter(|s| s.fog.is_some())
            .max_by(|a, b| a.volume.total_cmp(&b.volume))
            .and_then(|s| s.fog);
        Environment { sectors, virtual_sectors, level_links_virtual, fallback_fog }
    }

    fn sector_at(&self, p: Vec3) -> Option<&SectorFog> {
        // Matches `Rayman3.exe` `0x4fff40` (`SECT_fn_p_stFindSectorOfPoint`):
        // highest priority among containing non-virtual sectors, breaking ties
        // by minimum distance from `p` to the sector AABB centre `(lo + hi) * 0.5`.
        let mut best: Option<(&SectorFog, f32)> = None;
        for s in &self.sectors {
            if s.is_virtual || !p.cmpge(s.lo).all() || !p.cmple(s.hi).all() {
                continue;
            }
            let d2 = p.distance_squared(s.center);
            let better = match best {
                None => true,
                Some((b, bd2)) => s.priority > b.priority || (s.priority == b.priority && d2 < bd2),
            };
            if better {
                best = Some((s, d2));
            }
        }
        best.map(|(s, _)| s)
    }

    /// Zero-allocation visibility check for [`VisibleSectors`].
    #[inline]
    pub fn is_point_visible_fast(&self, vis: &VisibleSectors, p: Vec3) -> bool {
        match self.sector_at(p) {
            Some(sec) => vis.contains(sec.node),
            None => true,
        }
    }

    /// Populates `out` with the visible sector set and returns `true`, or returns
    /// `false` when outside every sector (meaning all sectors are visible).
    pub fn visible_sectors_into(&self, eye: Vec3, player: Option<Vec3>, out: &mut VisibleSectors) -> bool {
        let strictly_contains = |outer: &SectorFog, inner: &SectorFog| {
            inner.lo.cmpge(outer.lo).all() && inner.hi.cmple(outer.hi).all()
        };
        let contains = |s: &SectorFog, p: Vec3| p.cmpge(s.lo).all() && p.cmple(s.hi).all();
        let eye_sec = self.sector_at(eye);
        let active = match (eye_sec, player) {
            (Some(es), Some(pp)) if eye.distance_squared(pp) < 18.0 * 18.0 => {
                if let Some(ps) = self.sector_at(pp) {
                    if ps.node != es.node && (ps.priority > es.priority || (ps.priority == es.priority && strictly_contains(es, ps))) {
                        ps
                    } else {
                        es
                    }
                } else {
                    es
                }
            }
            (Some(es), _) => es,
            (None, Some(pp)) if eye.distance_squared(pp) < 18.0 * 18.0 => match self.sector_at(pp) {
                Some(ps) => ps,
                None => return false,
            },
            (None, _) => return false,
        };
        out.clear();
        let add_sector = |vis: &mut VisibleSectors, s: &SectorFog| {
            vis.insert(s.node);
            for &g in &s.graphic_sectors {
                vis.insert(g);
            }
        };
        add_sector(out, active);
        // When `eye` sits inside overlapping equal-priority non-virtual sectors at
        // a room junction (e.g. `Tower_10` at `(-35.4, 3.4, 37.1)` where `node=352`
        // overlaps `173`, `178`, `297` and `352 -> 297 -> {173, 178}`), include
        // peer sectors that are graph-connected to `active` (directly or via a
        // shared visible hub) so looking into the connected corridor never culls
        // the entire room, while keeping unrelated overlapping enclosures (such as
        // `moor_19` tunnel Sector 66 vs Céloche arena Sector 98) strictly culled.
        for s in &self.sectors {
            if s.is_virtual
                || s.node == active.node
                || s.priority != active.priority
                || !contains(s, eye)
                || strictly_contains(active, s)
                || strictly_contains(s, active)
            {
                continue;
            }
            let connected = active.graphic_sectors.contains(&s.node)
                || s.graphic_sectors.contains(&active.node)
                || active.graphic_sectors.iter().any(|&hub| {
                    self.sectors
                        .iter()
                        .find(|h| h.node == hub && !h.is_virtual)
                        .is_some_and(|h| h.graphic_sectors.contains(&s.node))
                });
            if connected {
                add_sector(out, s);
            }
        }
        if let Some(pp) = player.filter(|pp| eye.distance_squared(*pp) < 18.0 * 18.0 && !contains(active, *pp)) {
            if let Some(ps) = self.sector_at(pp) {
                if ps.node != active.node && ps.priority == active.priority && !strictly_contains(ps, active) {
                    add_sector(out, ps);
                }
            }
        }
        if active.graphic_sectors.is_empty() || !self.level_links_virtual {
            for &v in &self.virtual_sectors {
                out.insert(v);
            }
        }
        true
    }

    /// Set of sector `NodeId`s visible from `eye` (optionally anchored to the
    /// nearby `player` position when the 3rd-person camera clips slightly outside
    /// a smaller enclosed interior sector's border, e.g. `Swamp_60` Sector 117 cellar).
    /// Matches `Rayman3.exe` `0x4d05eb..0x4d0668`: draws the active sector and
    /// its authored `graphic_sectors` without unioning unrelated overlapping
    /// sectors (such as `moor_19` Sector 98 slicing into underwater tunnel Sector 66).
    /// Returns `None` when outside every sector (free camera high in the sky).
    #[cfg(test)]
    pub fn visible_sectors(&self, eye: Vec3, player: Option<Vec3>) -> Option<HashSet<NodeId>> {
        let mut fast = VisibleSectors::default();
        if !self.visible_sectors_into(eye, player, &mut fast) {
            return None;
        }
        let mut vis = HashSet::new();
        for (wi, &word) in fast.bits.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                vis.insert((wi << 6) + b);
                w &= w - 1;
            }
        }
        for &n in &fast.overflow {
            vis.insert(n);
        }
        Some(vis)
    }

    /// The fog at `eye`: that of the sector containing it, the highest
    /// priority and then closest to sector centre (`0x4fff40`). Outside every
    /// sector with fog, the fog of the largest sector (the level's outdoors).
    pub fn fog_at(&self, eye: Vec3) -> Option<Fog> {
        let mut best: Option<(&SectorFog, f32)> = None;
        for s in &self.sectors {
            if s.is_virtual || s.fog.is_none() || !eye.cmpge(s.lo).all() || !eye.cmple(s.hi).all() {
                continue;
            }
            let d2 = eye.distance_squared(s.center);
            let better = match best {
                None => true,
                Some((b, bd2)) => s.priority > b.priority || (s.priority == b.priority && d2 < bd2),
            };
            if better {
                best = Some((s, d2));
            }
        }
        best.and_then(|(s, _)| s.fog).or(self.fallback_fog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r3_data::install;
    use r3_data::level::Level;

    #[test]
    fn moor_19_virtual_underwater_dome_culled_at_entrance() {
        let Some(root) = install::guess() else { return };
        let Some(dir) = install::data_dir(&root) else { return };
        let level = Level::load(&dir, "moor_19").unwrap();
        let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
        let env = Environment::new(&sectors);

        // Find the virtual underwater arena backdrop (`lvl:0x27f818`) and
        // entrance skybox (`lvl:0x25fcc4`) by their scene node addresses.
        let find_node = |off: u32| {
            level
                .scene
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.at.offset == off)
                .map(|(i, _)| i)
        };
        let underwater_dome = find_node(0x27f818).expect("underwater virtual sector lvl:0x27f818");
        let entrance_sky = find_node(0x25fcc4).expect("entrance sky virtual sector lvl:0x25fcc4");

        // Near `XAP_Barrel` in the entrance area: underwater dome must NOT be
        // visible (otherwise it slices across the grass as a cyan wall), while
        // the entrance skybox stays visible.
        let vis_entrance = env
            .visible_sectors(Vec3::new(239.9, -191.0, -8.9), None)
            .expect("entrance position should be inside a sector");
        assert!(!vis_entrance.contains(&underwater_dome), "underwater backdrop dome must be culled at entrance");
        assert!(vis_entrance.contains(&entrance_sky), "entrance skybox must remain visible at entrance");

        // Inside the underwater Céloche arena: underwater dome MUST be visible.
        let vis_underwater = env
            .visible_sectors(Vec3::new(52.8, 54.0, -43.7), None)
            .expect("underwater position should be inside a sector");
        assert!(vis_underwater.contains(&underwater_dome), "underwater backdrop dome must stay visible underwater");
    }

    #[test]
    fn swamp_83_overlap_keeps_surrounding_world_visible() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(install::guess)
            .and_then(|d| install::data_dir(&d))
        else {
            return;
        };
        let level = Level::load(&dir, "swamp_83").unwrap();
        let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
        let env = Environment::new(&sectors);
        let eye = Vec3::new(-560.8, -53.7, -29.4);
        let vis = env
            .visible_sectors(eye, Some(Vec3::new(-563.0, -54.0, -34.0)))
            .expect("swamp_83 overlap eye must be in a sector");
        assert!(vis.contains(&194), "center-distance tie-breaker must select Sector 194 at {eye:.1?}");
        assert!(vis.contains(&189), "Sector 194's linked Sector 189 must remain visible");
    }

    #[test]
    fn moor_19_underwater_tunnel_culls_celoche_arena_sector_98() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(install::guess)
            .and_then(|d| install::data_dir(&d))
        else {
            return;
        };
        let level = Level::load(&dir, "moor_19").unwrap();
        let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
        let env = Environment::new(&sectors);
        let eye = Vec3::new(178.6, -57.5, -50.1);
        let vis = env
            .visible_sectors(eye, Some(Vec3::new(176.0, -58.0, -51.5)))
            .expect("moor_19 tunnel eye must be in a sector");
        assert!(vis.contains(&66), "underwater tunnel Sector 66 must be visible");
        assert!(!vis.contains(&98), "Céloche arena Sector 98 must NOT clip into underwater tunnel Sector 66");
    }

    #[test]
    fn tower_10_junction_keeps_room_visible() {
        let Some(dir) = std::env::var_os("R3_DATA")
            .map(std::path::PathBuf::from)
            .or_else(install::guess)
            .and_then(|d| install::data_dir(&d))
        else {
            return;
        };
        let level = Level::load(&dir, "Tower_10").unwrap();
        let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
        let env = Environment::new(&sectors);
        let eye = Vec3::new(-35.4, 3.4, 37.1);
        let vis = env
            .visible_sectors(eye, None)
            .expect("Tower_10 junction eye must be in a sector");
        for &sec in &[173usize, 178, 297, 324, 352] {
            assert!(
                vis.contains(&sec),
                "Tower_10 junction at {eye:.1?} must keep connected sector {sec} visible (vis={vis:?})"
            );
        }
    }

    #[test]
    fn visible_sectors_bitset_handles_inline_and_overflow_ids() {
        let mut vis = VisibleSectors::default();
        assert!(!vis.contains(0));
        assert!(!vis.contains(1500));
        vis.insert(0);
        vis.insert(63);
        vis.insert(64);
        vis.insert(1023);
        vis.insert(1500);
        vis.insert(1500);
        assert!(vis.contains(0));
        assert!(vis.contains(63));
        assert!(vis.contains(64));
        assert!(vis.contains(1023));
        assert!(vis.contains(1500));
        assert!(!vis.contains(65));
        assert!(!vis.contains(1501));
        vis.clear();
        assert!(!vis.contains(0));
        assert!(!vis.contains(1023));
        assert!(!vis.contains(1500));
    }
}
