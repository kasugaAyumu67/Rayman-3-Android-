//! What can be stood on and bumped into: the triangles of the level's
//! collision meshes in a grid, with sphere contacts (for the bodies of
//! characters) and rays (for the scripts' lines of sight and ground probes).
//!
//! Most of the level is fixed. The objects scripts move (platforms, doors)
//! keep their triangles where the level put them; a query takes the sphere or
//! ray back to that place, so moving them costs nothing.

use std::collections::HashMap;

use glam::{Mat4, Vec3};
use r3_data::level::collision::{flags, Collision};
use r3_data::level::geometry::StaticGeometry;
use r3_data::level::memory::Ptr;
use r3_data::level::scene::NodeId;

use crate::world::Spo;

/// Width of a cell of the grid, in metres.
const CELL: f32 = 4.0;
/// A triangle that would fill more cells than this is tested by every query.
const MAX_CELLS: i64 = 64;

/// One triangle of collision geometry.
#[derive(Debug, Clone, Copy)]
pub struct Surface {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    /// Points away from the solid side.
    pub normal: Vec3,
    /// What the surface is (see [`r3_data::level::collision::flags`]).
    pub flags: u16,
    /// What scripts see of the surface.
    pub ai_type: u32,
    /// Scene SuperObject pointer of the static/moving object owning this surface.
    pub spo: Option<Ptr>,
}

impl Surface {
    fn min(&self) -> Vec3 {
        self.a.min(self.b).min(self.c)
    }

    fn max(&self) -> Vec3 {
        self.a.max(self.b).max(self.c)
    }
}

/// How a surface lies for something standing on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Ground,
    Wall,
    Ceiling,
}

/// Steepest slope that counts as ground: the cosine of the angle from flat.
pub const GROUND_COS: f32 = 0.7;

impl Kind {
    pub fn of(normal: Vec3) -> Kind {
        if normal.z >= GROUND_COS {
            Kind::Ground
        } else if normal.z <= -GROUND_COS {
            Kind::Ceiling
        } else {
            Kind::Wall
        }
    }

    /// Classifies a surface taking its material flags into account:
    /// - Authored `CLIMBABLE_WALL` surfaces (even slanted ones up to ~65°, e.g.
    ///   `wood_19` `n.z ≈ 0.581` or `mount_50` `n.z ≈ 0.463` whose triangle edges
    ///   can push `c.push.z >= GROUND_COS`) always stay `Kind::Wall` so climbing
    ///   never falsely snaps to ground.
    /// - Authored `SLIDE` chutes (e.g. `Flash_30`, ~65°, `normal.z ≈ 0.41`) still
    ///   count as ground so Rayman enters his slide behaviour instead of hitting a wall.
    pub fn of_surface(normal: Vec3, flags: u16) -> Kind {
        if flags & flags::CLIMBABLE_WALL != 0 && normal.z.abs() < 0.92 {
            Kind::Wall
        } else if normal.z >= GROUND_COS || (flags & flags::SLIDE != 0 && normal.z > 0.15) {
            Kind::Ground
        } else if normal.z <= -GROUND_COS {
            Kind::Ceiling
        } else {
            Kind::Wall
        }
    }
}

/// Where a sphere touches (or nearly touches) the level.
#[derive(Debug, Clone, Copy)]
pub struct Contact {
    pub point: Vec3,
    /// The direction that takes the sphere out of the surface.
    pub push: Vec3,
    /// The normal of the triangle.
    pub face: Vec3,
    /// How far the sphere is into the surface (negative within the skin).
    pub depth: f32,
    pub flags: u16,
    pub ai_type: u32,
    /// The object that scripts move which the surface belongs to.
    pub mover: Option<usize>,
    /// Scene SuperObject pointer of the surface's owner (`GetSPO_GetCollidedSPO`).
    pub spo: Option<Ptr>,
    /// Owning dynamic actor when the surface came from an actor-backed `ZDR`
    /// (`BEN_hidden_*`, `BEN_turning_*`, crates, barrels).
    pub actor: Option<usize>,
}

impl Contact {
    pub fn kind(&self) -> Kind {
        Kind::of_surface(self.face, self.flags)
    }

    pub fn is_water(&self) -> bool {
        self.flags & flags::WATER != 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub point: Vec3,
    pub normal: Vec3,
    /// Distance from the origin.
    pub distance: f32,
    pub flags: u16,
    pub ai_type: u32,
    pub spo: Option<Ptr>,
    /// Moving SPO index (`CollisionWorld::movers`) when the ray hit a scripted mover.
    pub mover: Option<usize>,
    /// Owning actor when the ray hit an actor-backed `ZDR` (`actor_movers`).
    pub actor: Option<usize>,
}

/// Visual triangle carrying an authored UV scroll velocity, converted into
/// world-space velocity via `Rayman3.exe` `0x4fcfe0` for `GetScrollSpeed`.
#[derive(Debug, Clone, Copy)]
struct ScrollTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    scroll: Vec3,
}

#[derive(Debug)]
struct Mover {
    spo: usize,
    sector: Option<NodeId>,
    surfaces: Vec<Surface>,
    min: Vec3,
    max: Vec3,
    /// Takes the object from where the level put it to where it is.
    delta: Mat4,
    inverse: Mat4,
    solid: bool,
}

#[derive(Debug)]
struct ActorMover {
    actor: usize,
    surfaces: Vec<Surface>,
    min: Vec3,
    max: Vec3,
    delta: Mat4,
    inverse: Mat4,
    solid: bool,
}

#[derive(Debug, Default)]
pub struct CollisionWorld {
    surfaces: Vec<Surface>,
    /// Owning non-virtual sector for each static surface in `surfaces` (`None`
    /// for virtual/root sectors or synthetic test geometry, which always collide).
    surface_sectors: Vec<Option<NodeId>>,
    /// Per non-virtual sector: `{self} ∪ collision_sectors` (`Rayman3.exe` `0x59067b..0x5906f0`).
    sector_collide: HashMap<NodeId, Vec<NodeId>>,
    grid: HashMap<[i32; 3], Vec<u32>>,
    big: Vec<u32>,
    movers: Vec<Mover>,
    actor_movers: Vec<ActorMover>,
    /// Per static/moving IPO SuperObject pointer: scrolling visual triangles
    /// used by `GetScrollSpeed` / `MTGetScrollSpeed` (`Rayman3.exe` `0x45d310`).
    scroll_by_spo: HashMap<Ptr, Vec<ScrollTri>>,
}

fn cell_of(p: Vec3) -> [i32; 3] {
    [(p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32, (p.z / CELL).floor() as i32]
}

impl CollisionWorld {
    /// Places the level's collision meshes. `mover_of_node` says which
    /// objects scripts move; `spo_of_node` maps every scene node to its
    /// SuperObject pointer so `GetSPO_GetCollidedSPO` resolves static ledges
    /// as well as moving platforms; `sector_of_node` maps static nodes to their
    /// owning non-virtual sector so overlapping rooms only collide with their
    /// own sector and `collision_sectors@0x30` (`Rayman3.exe` `0x59067b..0x5906f0`).
    pub fn new(
        collision: &Collision,
        mover_of_node: &HashMap<NodeId, usize>,
        spo_of_node: &HashMap<NodeId, Ptr>,
        sector_of_node: &HashMap<NodeId, NodeId>,
        sectors: &[r3_data::level::sector::Sector],
    ) -> CollisionWorld {
        let mut world = CollisionWorld::default();
        for s in sectors {
            if !s.is_virtual {
                let mut allowed = Vec::with_capacity(1 + s.collision_sectors.len());
                allowed.push(s.node);
                for &n in &s.collision_sectors {
                    if !allowed.contains(&n) {
                        allowed.push(n);
                    }
                }
                world.sector_collide.insert(s.node, allowed);
            }
        }
        let mut movers: HashMap<usize, (Option<Option<NodeId>>, Vec<Surface>)> = HashMap::new();
        for instance in &collision.instances {
            let Some(mesh) = collision.meshes.get(&instance.mesh) else { continue };
            let m = Mat4::from_cols_array_2d(&instance.transform);
            let vertices: Vec<Vec3> = mesh.vertices.iter().map(|v| m.transform_point3(Vec3::from(*v))).collect();
            let spo_ptr = spo_of_node.get(&instance.node).copied();
            let owner_sector = sector_of_node.get(&instance.node).copied();
            let into = match mover_of_node.get(&instance.node) {
                Some(&spo) => {
                    let entry = movers.entry(spo).or_insert((None, Vec::new()));
                    entry.0 = Some(match entry.0 {
                        None => owner_sector,
                        Some(prev) if prev == owner_sector => prev,
                        Some(_) => None,
                    });
                    Some(&mut entry.1)
                }
                None => None,
            };
            let mut placed = Vec::new();
            for group in &mesh.triangles {
                let material = group.material.and_then(|p| collision.materials.get(&p));
                let (surface_flags, ai_type) = material.and_then(|m| m.collide).map_or((0, 0), |c| (c.flags, c.ai_type));
                for (i, t) in group.triangles.iter().enumerate() {
                    let (Some(&a), Some(&b), Some(&c)) = (vertices.get(t[0] as usize), vertices.get(t[1] as usize), vertices.get(t[2] as usize)) else { continue };
                    let Some(normal) = face_normal(a, b, c, group.normals.get(i).map(|n| m.transform_vector3(Vec3::from(*n)))) else { continue };
                    placed.push(Surface { a, b, c, normal, flags: surface_flags, ai_type, spo: spo_ptr });
                }
            }
            match into {
                Some(list) => list.extend(placed),
                None => {
                    let count = placed.len();
                    world.surfaces.extend(placed);
                    world.surface_sectors.extend(std::iter::repeat_n(owner_sector, count));
                }
            }
        }
        for i in 0..world.surfaces.len() {
            world.index(i as u32);
        }
        let mut movers: Vec<_> = movers.into_iter().collect();
        movers.sort_by_key(|(spo, _)| *spo);
        for (spo, (sector, surfaces)) in movers {
            let (min, max) = surfaces.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), s| (lo.min(s.min()), hi.max(s.max())));
            world.movers.push(Mover { spo, sector: sector.flatten(), surfaces, min, max, delta: Mat4::IDENTITY, inverse: Mat4::IDENTITY, solid: true });
        }
        world
    }

    fn index(&mut self, i: u32) {
        let s = &self.surfaces[i as usize];
        let (lo, hi) = (cell_of(s.min()), cell_of(s.max()));
        let count = (0..3).map(|k| (hi[k] - lo[k] + 1) as i64).product::<i64>();
        if count > MAX_CELLS {
            self.big.push(i);
            return;
        }
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    self.grid.entry([x, y, z]).or_default().push(i);
                }
            }
        }
    }

    /// Adds a fixed surface.
    pub fn add(&mut self, s: Surface) {
        self.surfaces.push(s);
        self.surface_sectors.push(None);
        self.index(self.surfaces.len() as u32 - 1);
    }

    /// The sector IDs whose static collision surfaces are active for an actor
    /// standing in `sector` (`{sector} ∪ sector.collision_sectors`).
    pub fn allowed_sectors(&self, sector: Option<NodeId>) -> Option<&[NodeId]> {
        sector.and_then(|s| self.sector_collide.get(&s).map(Vec::as_slice))
    }

    #[cfg(test)]
    pub(crate) fn add_mover(&mut self, spo: usize, surfaces: Vec<Surface>, delta: Mat4) {
        let (min, max) = surfaces.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), s| (lo.min(s.min()), hi.max(s.max())));
        self.movers.push(Mover { spo, sector: None, surfaces, min, max, delta, inverse: delta.inverse(), solid: true });
    }

    pub fn triangle_count(&self) -> usize {
        self.surfaces.len() + self.movers.iter().map(|m| m.surfaces.len()).sum::<usize>()
    }

    /// Indexes static visual triangles whose layer-0 texture scrolls (`scroll != [0, 0]`)
    /// so `GetScrollSpeed` / `MTGetScrollSpeed` (`Rayman3.exe` `0x45d310` → `0x4fcfe0`)
    /// can compute the exact world-space scroll tangent at any contact point.
    pub fn attach_scroll_surfaces(&mut self, geo: &StaticGeometry, spo_of_node: &HashMap<NodeId, Ptr>) {
        self.scroll_by_spo.clear();
        for inst in &geo.instances {
            let Some(&spo_ptr) = spo_of_node.get(&inst.node) else { continue };
            let Some(mesh) = geo.meshes.get(&inst.mesh) else { continue };
            let m = Mat4::from_cols_array_2d(&inst.transform);
            for part in &mesh.parts {
                let Some(mat) = part.material.and_then(|p| geo.materials.get(&p)) else { continue };
                let Some(layer) = mat.layers.first() else { continue };
                let [su, sv] = layer.scroll;
                if su.abs() < 1e-9 && sv.abs() < 1e-9 {
                    continue;
                }
                if part.uv_maps.is_empty() {
                    continue;
                }
                let uv_map = &part.uv_maps[layer.uv_map as usize % part.uv_maps.len()];
                // Exact `Rayman3.exe` `0x4fd07d..0x4fd0ae`: negate scroll speed and scale by 60.0.
                let du = -su * 60.0;
                let dv = -sv * 60.0;
                let list = self.scroll_by_spo.entry(spo_ptr).or_default();
                for (t_idx, tri) in part.triangles.iter().enumerate() {
                    let (Some(&p0), Some(&p1), Some(&p2)) = (
                        mesh.vertices.get(tri[0] as usize),
                        mesh.vertices.get(tri[1] as usize),
                        mesh.vertices.get(tri[2] as usize),
                    ) else {
                        continue;
                    };
                    let Some(uv_tri) = uv_map.get(t_idx) else { continue };
                    let (Some(&uv0), Some(&uv1), Some(&uv2)) = (
                        part.uvs.get(uv_tri[0] as usize),
                        part.uvs.get(uv_tri[1] as usize),
                        part.uvs.get(uv_tri[2] as usize),
                    ) else {
                        continue;
                    };
                    let u10 = uv1[0] - uv0[0];
                    let v10 = uv1[1] - uv0[1];
                    let u20 = uv2[0] - uv0[0];
                    let v20 = uv2[1] - uv0[1];
                    let det = u10 * v20 - v10 * u20;
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let b1 = (v20 * du - u20 * dv) * inv_det;
                    let b2 = (-v10 * du + u10 * dv) * inv_det;
                    let a = m.transform_point3(Vec3::from(p0));
                    let b = m.transform_point3(Vec3::from(p1));
                    let c = m.transform_point3(Vec3::from(p2));
                    let scroll = (b - a) * b1 + (c - a) * b2;
                    if scroll.is_finite() && scroll.length_squared() > 1e-12 {
                        list.push(ScrollTri { a, b, c, scroll });
                    }
                }
            }
        }
    }

    /// World-space texture scroll velocity on `spo` at world contact `point`.
    pub fn scroll_at(&self, spo: Ptr, mover: Option<usize>, point: Vec3) -> Vec3 {
        let Some(tris) = self.scroll_by_spo.get(&spo) else { return Vec3::ZERO };
        let mover_ref = mover.and_then(|i| self.movers.iter().find(|m| m.spo == i));
        let query = mover_ref.map_or(point, |m| m.inverse.transform_point3(point));
        let mut best_d2 = f32::INFINITY;
        let mut best_scroll = Vec3::ZERO;
        for t in tris {
            let cp = closest_point(query, t.a, t.b, t.c);
            let d2 = (query - cp).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_scroll = t.scroll;
            }
        }
        if let Some(m) = mover_ref {
            m.delta.transform_vector3(best_scroll)
        } else {
            best_scroll
        }
    }

    /// Attaches solid character `ZDR` meshes (`Mic_mCrateToBreak`, `Mic_mBarrel`, etc.)
    /// mapped by scene `NodeId -> ActorId`. Actors listed in `projectile_pass_actors`
    /// keep solid character collision while letting projectiles (`SPIDER`/`SHOOT`)
    /// pass through (so Shock Rockets don't detonate prematurely on Master Kaag's
    /// legs before reaching his cockpit lock).
    pub fn attach_actor_zdr(
        &mut self,
        collision: &Collision,
        actor_of_node: &HashMap<NodeId, usize>,
        projectile_pass_actors: &std::collections::HashSet<usize>,
    ) {
        let mut by_actor: HashMap<usize, Vec<Surface>> = HashMap::new();
        for instance in &collision.actor_instances {
            let Some(&actor) = actor_of_node.get(&instance.node) else { continue };
            let Some(mesh) = collision.meshes.get(&instance.mesh) else { continue };
            let extra_flags = if projectile_pass_actors.contains(&actor) {
                flags::WALL | flags::PASS_PROJECTILE
            } else {
                0
            };
            let m = Mat4::from_cols_array_2d(&instance.transform);
            let vertices: Vec<Vec3> = mesh.vertices.iter().map(|v| m.transform_point3(Vec3::from(*v))).collect();
            let list = by_actor.entry(actor).or_default();
            for group in &mesh.triangles {
                let material = group.material.and_then(|p| collision.materials.get(&p));
                let (surface_flags, ai_type) = material.and_then(|m| m.collide).map_or((0, 0), |c| (c.flags, c.ai_type));
                for (i, t) in group.triangles.iter().enumerate() {
                    let (Some(&a), Some(&b), Some(&c)) = (vertices.get(t[0] as usize), vertices.get(t[1] as usize), vertices.get(t[2] as usize)) else { continue };
                    let Some(normal) = face_normal(a, b, c, group.normals.get(i).map(|n| m.transform_vector3(Vec3::from(*n)))) else { continue };
                    list.push(Surface { a, b, c, normal, flags: surface_flags | extra_flags, ai_type, spo: None });
                }
            }
        }
        let mut entries: Vec<_> = by_actor.into_iter().collect();
        entries.sort_by_key(|(a, _)| *a);
        for (actor, surfaces) in entries {
            if surfaces.is_empty() {
                continue;
            }
            let (min, max) = surfaces.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), s| (lo.min(s.min()), hi.max(s.max())));
            self.actor_movers.push(ActorMover {
                actor,
                surfaces,
                min,
                max,
                delta: Mat4::IDENTITY,
                inverse: Mat4::IDENTITY,
                solid: false,
            });
        }
    }

    /// Updates actor-backed `ZDR` collision volumes from live actor transforms
    /// and `NO_COLLISION` (`spo_flags & 1`) state.
    pub fn follow_actors(&mut self, actors: &[crate::world::Actor]) {
        for m in &mut self.actor_movers {
            let Some(a) = actors.get(m.actor) else {
                m.solid = false;
                continue;
            };
            let zdr_off = a.zones.as_ref().is_some_and(|z| z.is_forced_off(r3_data::level::collision::ZoneKind::Zdr, 0));
            m.solid = a.active && !a.template && (a.spo_flags & 1 == 0) && !zdr_off;
            if m.solid {
                m.delta = a.render_transform();
                m.inverse = m.delta.inverse();
            }
        }
    }

    /// Follows the objects that scripts move.
    pub fn follow(&mut self, spos: &[Spo]) {
        for m in &mut self.movers {
            let spo = &spos[m.spo];
            m.delta = spo.delta();
            m.inverse = m.delta.inverse();
            m.solid = spo.flags & 1 == 0;
        }
    }

    /// How far a mover has moved since the level put it in place.
    pub fn mover_delta(&self, spo: usize) -> Option<Mat4> {
        self.movers.iter().find(|m| m.spo == spo).map(|m| m.delta)
    }

    fn candidates(&self, lo: Vec3, hi: Vec3, out: &mut Vec<u32>) {
        let (lo, hi) = (cell_of(lo), cell_of(hi));
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    if let Some(list) = self.grid.get(&[x, y, z]) {
                        out.extend_from_slice(list);
                    }
                }
            }
        }
        out.extend_from_slice(&self.big);
        out.sort_unstable();
        out.dedup();
    }

    /// Everything a sphere touches, or comes within `skin` of.
    pub fn contacts(&self, centre: Vec3, radius: f32, skin: f32, out: &mut Vec<Contact>) {
        self.contacts_excluding(None, centre, radius, skin, out);
    }

    /// Like [`Self::contacts`], skipping any actor-backed `ZDR` belonging to `exclude_actor`.
    pub fn contacts_excluding(&self, exclude_actor: Option<usize>, centre: Vec3, radius: f32, skin: f32, out: &mut Vec<Contact>) {
        self.contacts_in_sectors(exclude_actor, None, centre, radius, skin, out);
    }

    /// Like [`Self::contacts_excluding`], restricting static world surfaces to
    /// `allowed_sectors` (when `Some`) plus surfaces without a non-virtual sector.
    pub fn contacts_in_sectors(
        &self,
        exclude_actor: Option<usize>,
        allowed_sectors: Option<&[NodeId]>,
        centre: Vec3,
        radius: f32,
        skin: f32,
        out: &mut Vec<Contact>,
    ) {
        let reach = Vec3::splat(radius + skin);
        let mut near = Vec::new();
        self.candidates(centre - reach, centre + reach, &mut near);
        for i in near {
            if let Some(allowed) = allowed_sectors {
                if let Some(sec) = self.surface_sectors.get(i as usize).copied().flatten() {
                    if !allowed.contains(&sec) {
                        continue;
                    }
                }
            }
            let s = &self.surfaces[i as usize];
            if let Some(c) = touch(s, centre, radius, skin) {
                out.push(Contact { mover: None, actor: None, ..c });
            }
        }
        for m in &self.movers {
            if !m.solid {
                continue;
            }
            if let (Some(allowed), Some(sec)) = (allowed_sectors, m.sector) {
                if !allowed.contains(&sec) {
                    continue;
                }
            }
            let local = m.inverse.transform_point3(centre);
            if local.cmplt(m.min - reach).any() || local.cmpgt(m.max + reach).any() {
                continue;
            }
            for s in &m.surfaces {
                if let Some(c) = touch(s, local, radius, skin) {
                    out.push(Contact {
                        point: m.delta.transform_point3(c.point),
                        push: m.delta.transform_vector3(c.push).normalize_or_zero(),
                        face: m.delta.transform_vector3(c.face).normalize_or_zero(),
                        mover: Some(m.spo),
                        actor: None,
                        ..c
                    });
                }
            }
        }
        for m in &self.actor_movers {
            if !m.solid || exclude_actor == Some(m.actor) {
                continue;
            }
            let local = m.inverse.transform_point3(centre);
            if local.cmplt(m.min - reach).any() || local.cmpgt(m.max + reach).any() {
                continue;
            }
            for s in &m.surfaces {
                if let Some(c) = touch(s, local, radius, skin) {
                    out.push(Contact {
                        point: m.delta.transform_point3(c.point),
                        push: m.delta.transform_vector3(c.push).normalize_or_zero(),
                        face: m.delta.transform_vector3(c.face).normalize_or_zero(),
                        mover: None,
                        actor: Some(m.actor),
                        ..c
                    });
                }
            }
        }
    }

    /// The first surface along a segment from `from` to `to`. With `front_only`
    /// surfaces seen from behind let it through.
    pub fn ray(&self, from: Vec3, to: Vec3, front_only: bool) -> Option<RayHit> {
        self.ray_where(from, to, front_only, |flags| flags & (flags::NO_COLLISION | flags::WATER) == 0)
    }

    /// Like [`Self::ray`], restricting static surfaces to `allowed_sectors`.
    pub fn ray_in_sectors(&self, allowed_sectors: Option<&[NodeId]>, from: Vec3, to: Vec3, front_only: bool) -> Option<RayHit> {
        self.ray_where_in_sectors_excluding(None, allowed_sectors, from, to, front_only, |flags| flags & (flags::NO_COLLISION | flags::WATER) == 0)
    }

    /// Like [`Self::ray_in_sectors`], skipping any actor-backed `ZDR` belonging to `exclude_actor`.
    pub fn ray_in_sectors_excluding(
        &self,
        exclude_actor: Option<usize>,
        allowed_sectors: Option<&[NodeId]>,
        from: Vec3,
        to: Vec3,
        front_only: bool,
    ) -> Option<RayHit> {
        self.ray_where_in_sectors_excluding(exclude_actor, allowed_sectors, from, to, front_only, |flags| {
            flags & (flags::NO_COLLISION | flags::WATER) == 0
        })
    }

    /// Like [`Self::ray`], among the surfaces whose flags pass `keep`.
    pub fn ray_where(&self, from: Vec3, to: Vec3, front_only: bool, keep: impl Fn(u16) -> bool) -> Option<RayHit> {
        self.ray_where_in_sectors_excluding(None, None, from, to, front_only, keep)
    }

    /// Ray against static level terrain only (excluding moving SPOs and
    /// dynamic actor colliders such as `Perso_4`/`Perso_5` foot meshes).
    pub fn ray_static_where(&self, from: Vec3, to: Vec3, front_only: bool, keep: impl Fn(u16) -> bool) -> Option<RayHit> {
        let d = to - from;
        let length = d.length();
        if length < 1e-6 {
            return None;
        }
        let dir = d / length;
        let mut best: Option<RayHit> = None;
        let mut near = Vec::new();
        self.walk(from, to, &mut near);
        for i in near {
            let s = &self.surfaces[i as usize];
            if !keep(s.flags) {
                continue;
            }
            if let Some(t) = hit_triangle(s, from, dir, length, front_only) {
                if best.as_ref().is_none_or(|b| t < b.distance) {
                    best = Some(RayHit { point: from + dir * t, normal: s.normal, distance: t, flags: s.flags, ai_type: s.ai_type, spo: s.spo, mover: None, actor: None });
                }
            }
        }
        best
    }

    pub fn ray_where_in_sectors(&self, allowed_sectors: Option<&[NodeId]>, from: Vec3, to: Vec3, front_only: bool, keep: impl Fn(u16) -> bool) -> Option<RayHit> {
        self.ray_where_in_sectors_excluding(None, allowed_sectors, from, to, front_only, keep)
    }

    pub fn ray_where_in_sectors_excluding(
        &self,
        exclude_actor: Option<usize>,
        allowed_sectors: Option<&[NodeId]>,
        from: Vec3,
        to: Vec3,
        front_only: bool,
        keep: impl Fn(u16) -> bool,
    ) -> Option<RayHit> {
        let d = to - from;
        let length = d.length();
        if length < 1e-6 {
            return None;
        }
        let world_dir = d / length;
        let mut best: Option<RayHit> = None;
        let consider = |s: &Surface, origin: Vec3, ray_dir: Vec3, mover: Option<usize>, actor: Option<usize>, back: &dyn Fn(Vec3) -> Vec3, best: &mut Option<RayHit>| {
            if !keep(s.flags) {
                return;
            }
            if let Some(t) = hit_triangle(s, origin, ray_dir, length, front_only) {
                if best.as_ref().is_none_or(|b| t < b.distance) {
                    let normal = back(s.normal);
                    *best = Some(RayHit { point: from + world_dir * t, normal, distance: t, flags: s.flags, ai_type: s.ai_type, spo: s.spo, mover, actor });
                }
            }
        };
        let mut near = Vec::new();
        self.walk(from, to, &mut near);
        for i in near {
            if let Some(allowed) = allowed_sectors {
                if let Some(sec) = self.surface_sectors.get(i as usize).copied().flatten() {
                    if !allowed.contains(&sec) {
                        continue;
                    }
                }
            }
            consider(&self.surfaces[i as usize], from, world_dir, None, None, &|n| n, &mut best);
        }
        for m in &self.movers {
            if !m.solid {
                continue;
            }
            if let (Some(allowed), Some(sec)) = (allowed_sectors, m.sector) {
                if !allowed.contains(&sec) {
                    continue;
                }
            }
            let (o, e) = (m.inverse.transform_point3(from), m.inverse.transform_point3(to));
            let local_dir = (e - o).normalize_or_zero();
            let scale = (e - o).length() / length;
            // a rigid motion keeps lengths; a scaled one would need the distance rescaled
            if (scale - 1.0).abs() > 1e-3 || local_dir == Vec3::ZERO {
                continue;
            }
            let (lo, hi) = (o.min(e), o.max(e));
            if hi.cmplt(m.min).any() || lo.cmpgt(m.max).any() {
                continue;
            }
            let delta = m.delta;
            for s in &m.surfaces {
                consider(s, o, local_dir, Some(m.spo), None, &|n| delta.transform_vector3(n).normalize_or_zero(), &mut best);
            }
        }
        for m in &self.actor_movers {
            if !m.solid || exclude_actor == Some(m.actor) {
                continue;
            }
            let (o, e) = (m.inverse.transform_point3(from), m.inverse.transform_point3(to));
            let local_dir = (e - o).normalize_or_zero();
            let scale = (e - o).length() / length;
            if (scale - 1.0).abs() > 1e-3 || local_dir == Vec3::ZERO {
                continue;
            }
            let (lo, hi) = (o.min(e), o.max(e));
            if hi.cmplt(m.min).any() || lo.cmpgt(m.max).any() {
                continue;
            }
            let delta = m.delta;
            for s in &m.surfaces {
                consider(s, o, local_dir, None, Some(m.actor), &|n| delta.transform_vector3(n).normalize_or_zero(), &mut best);
            }
        }
        best
    }

    /// The surfaces that may lie along a segment, by walking the cells it crosses.
    fn walk(&self, from: Vec3, to: Vec3, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.big);
        let d = to - from;
        let mut cell = cell_of(from);
        let last = cell_of(to);
        let mut step = [0i32; 3];
        let mut next = [f32::INFINITY; 3];
        let mut per = [f32::INFINITY; 3];
        for k in 0..3 {
            if d[k] > 0.0 {
                step[k] = 1;
                next[k] = (((cell[k] + 1) as f32 * CELL) - from[k]) / d[k];
                per[k] = CELL / d[k];
            } else if d[k] < 0.0 {
                step[k] = -1;
                next[k] = ((cell[k] as f32 * CELL) - from[k]) / d[k];
                per[k] = -CELL / d[k];
            }
        }
        // a segment can't cross more cells than its length allows
        let limit = (d.abs().to_array().iter().sum::<f32>() / CELL) as usize + 4;
        for _ in 0..limit {
            if let Some(list) = self.grid.get(&cell) {
                out.extend_from_slice(list);
            }
            if cell == last {
                break;
            }
            let k = if next[0] <= next[1] && next[0] <= next[2] {
                0
            } else if next[1] <= next[2] {
                1
            } else {
                2
            };
            if next[k] > 1.0 {
                break;
            }
            cell[k] += step[k];
            next[k] += per[k];
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// The normal of a triangle, on the side the mesh's own normal points to.
fn face_normal(a: Vec3, b: Vec3, c: Vec3, stored: Option<Vec3>) -> Option<Vec3> {
    let n = (b - a).cross(c - a).normalize_or_zero();
    if n == Vec3::ZERO {
        return None;
    }
    Some(match stored {
        Some(s) if s.dot(n) < 0.0 => -n,
        _ => n,
    })
}

/// The point of a triangle closest to `p`.
pub fn closest_point(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

fn touch(s: &Surface, centre: Vec3, radius: f32, skin: f32) -> Option<Contact> {
    // behind the surface: inside the solid, nothing to push out of
    let side = (centre - s.a).dot(s.normal);
    if side < -radius * 0.5 {
        return None;
    }
    let closest = closest_point(centre, s.a, s.b, s.c);
    let to = centre - closest;
    let distance = to.length();
    if distance >= radius + skin {
        return None;
    }
    let push = if distance > 1e-5 && side >= 0.0 { to / distance } else { s.normal };
    Some(Contact { point: closest, push, face: s.normal, depth: radius - distance, flags: s.flags, ai_type: s.ai_type, mover: None, spo: s.spo, actor: None })
}

/// Distance along the ray to the triangle (Möller–Trumbore).
fn hit_triangle(s: &Surface, origin: Vec3, dir: Vec3, max: f32, front_only: bool) -> Option<f32> {
    let facing = dir.dot(s.normal);
    if front_only && facing >= 0.0 {
        return None;
    }
    let (e1, e2) = (s.b - s.a, s.c - s.a);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / det;
    let t0 = origin - s.a;
    let u = t0.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = t0.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (0.0..=max).contains(&t).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor() -> CollisionWorld {
        let mut w = CollisionWorld::default();
        let (a, b, c, d) = (Vec3::new(-10.0, -10.0, 0.0), Vec3::new(10.0, -10.0, 0.0), Vec3::new(10.0, 10.0, 0.0), Vec3::new(-10.0, 10.0, 0.0));
        for (p, q, r) in [(a, b, c), (a, c, d)] {
            w.surfaces.push(Surface { a: p, b: q, c: r, normal: Vec3::Z, flags: 0, ai_type: 0, spo: None });
        }
        for i in 0..2 {
            w.index(i);
        }
        w
    }

    #[test]
    fn a_sphere_on_a_floor_touches_it_from_above_only() {
        let w = floor();
        let mut hits = Vec::new();
        w.contacts(Vec3::new(3.0, -2.0, 0.7), 0.8, 0.0, &mut hits);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].depth - 0.1).abs() < 1e-5);
        assert_eq!(hits[0].kind(), Kind::Ground);
        assert!((hits[0].push - Vec3::Z).length() < 1e-5);
        hits.clear();
        w.contacts(Vec3::new(3.0, -2.0, 1.0), 0.8, 0.0, &mut hits);
        assert!(hits.is_empty());
        // within the skin it is reported but not inside
        w.contacts(Vec3::new(3.0, -2.0, 0.82), 0.8, 0.05, &mut hits);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].depth < 0.0);
        // below the floor is the solid side
        hits.clear();
        w.contacts(Vec3::new(3.0, -2.0, -2.0), 0.8, 0.0, &mut hits);
        assert!(hits.is_empty());
    }

    #[test]
    fn rays_find_the_floor_along_the_grid() {
        let w = floor();
        let hit = w.ray(Vec3::new(3.0, -2.0, 30.0), Vec3::new(3.0, -2.0, -30.0), true).unwrap();
        assert!((hit.distance - 30.0).abs() < 1e-4);
        assert_eq!(hit.normal, Vec3::Z);
        // from below, a front-only ray lets the floor through
        assert!(w.ray(Vec3::new(3.0, -2.0, -30.0), Vec3::new(3.0, -2.0, 30.0), true).is_none());
        assert!(w.ray(Vec3::new(3.0, -2.0, -30.0), Vec3::new(3.0, -2.0, 30.0), false).is_some());
        assert!(w.ray(Vec3::new(30.0, -2.0, 30.0), Vec3::new(30.0, -2.0, -30.0), false).is_none());
    }

    #[test]
    fn slopes_are_ground_until_they_are_steep() {
        let tilt = |degrees: f32| Vec3::new(degrees.to_radians().sin(), 0.0, degrees.to_radians().cos());
        assert_eq!(Kind::of(tilt(30.0)), Kind::Ground);
        assert_eq!(Kind::of(tilt(60.0)), Kind::Wall);
        assert_eq!(Kind::of(tilt(120.0)), Kind::Wall);
        assert_eq!(Kind::of(tilt(170.0)), Kind::Ceiling);
    }

    #[test]
    fn a_moved_object_is_touched_where_it_is_now() {
        let mut w = CollisionWorld::default();
        let wall = vec![Surface { a: Vec3::new(0.0, -5.0, 0.0), b: Vec3::new(0.0, 5.0, 0.0), c: Vec3::new(0.0, 0.0, 5.0), normal: Vec3::X, flags: 0, ai_type: 0, spo: None }];
        w.movers.push(Mover { spo: 0, sector: None, surfaces: wall, min: Vec3::new(0.0, -5.0, 0.0), max: Vec3::new(0.0, 5.0, 5.0), delta: Mat4::IDENTITY, inverse: Mat4::IDENTITY, solid: true });
        let mut hits = Vec::new();
        w.contacts(Vec3::new(0.5, 0.0, 1.0), 0.8, 0.0, &mut hits);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].mover, Some(0));
        // the wall moves two metres along X
        w.movers[0].delta = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        w.movers[0].inverse = w.movers[0].delta.inverse();
        hits.clear();
        w.contacts(Vec3::new(0.5, 0.0, 1.0), 0.8, 0.0, &mut hits);
        assert!(hits.is_empty());
        w.contacts(Vec3::new(2.5, 0.0, 1.0), 0.8, 0.0, &mut hits);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].point.x - 2.0).abs() < 1e-5);
    }
}
