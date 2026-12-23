//! The levels' point lights as real lights.
//!
//! The levels' geometry has its lighting baked into vertex colours (radiosity
//! that already includes these lights), so on their own they are only a
//! starting point. Here every point light (spherical, hotspot and type 7
//! lights) also shines on the level at draw time, per pixel, with a normal
//! from the surface: it lights the walls and floors around it, and the
//! nearest few cast shadows (`light_pass.rs`).
//!
//! A level has hundreds to a couple of thousand of them, most reaching only a
//! few units. They are put in a grid of cells once, when the level loads; the
//! level shader looks up the cell of the pixel and loops over the lights in
//! it. Nothing is chosen per frame except which lights get shadows.
//!
//! Like in the game a light belongs to its sector: it only lights what lies
//! inside the sector's box (fading out in the last units, as the boxes are
//! only roughly where rooms end). Lights that reach very far (the game puts
//! them in as sky fill, for characters) are left out: they would only brighten
//! everything evenly.

use std::collections::HashMap;

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Vec3};
use r3_data::level::sector::{LightKind, Sector};

/// Lights that reach farther (units) than this don't light the level
/// (character-only sky fill).
pub const MAX_RANGE: f32 = 40.0;
/// Static-geometry spherical lights (`object_lighted & 0x01`, such as the
/// vibrant `far = 44..77` disco tunnel lights in `sk8_00`/`sk8_10`/`sk8_20`)
/// are kept up to this radius so large glowing chambers stay richly lit.
pub const MAX_STATIC_RANGE: f32 = 80.0;
/// How wide the grid's cells are, in units (wider when the level is big).
const CELL: f32 = 4.0;
/// The grid has at most this many cells.
const MAX_CELLS: usize = 1_500_000;
/// A cell lists at most this many lights (the brightest).
pub const MAX_PER_CELL: usize = 24;

/// Lights that cast shadows at once, at most.
pub const MAX_SLOTS: usize = 6;
/// Transient real-time dynamic point lights (bomb explosion flashes, shockwaves,
/// boss shield impact flares) passed alongside shadow slots every frame.
pub const MAX_DYNAMIC_LIGHTS: usize = 4;
/// Width and height of one face of a light's shadow map, in texels.
pub const MAP_SIZE: u32 = 512;
/// Nearest distance a point light's shadow map sees (units).
pub const NEAR: f32 = 0.15;
/// A little more than 90°, so the soft edge of a shadow has room at a seam.
const FOV: f32 = 92.0 * std::f32::consts::PI / 180.0;
/// Lights farther from the eye than their own reach plus this get no shadow.
const SHADOW_REACH: f32 = 36.0;

/// How strongly the lights shine on the level.
pub const STRENGTH: f32 = 0.52;
/// The share of the baked light that stays: the lights add to it.
pub const BAKED_SHARE: f32 = 0.86;

/// A point light as the shader reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLight {
    /// xyz: where, w: radius of full strength (`near`)
    pub position_near: [f32; 4],
    /// rgb: colour (can be above 1, or negative), w: reach (`far`)
    pub color_far: [f32; 4],
    /// xyz: low corner of its sector's box, w: intensity (0 off, 1 on)
    pub lo_intensity: [f32; 4],
    /// xyz: high corner of its sector's box
    pub hi: [f32; 4],
}

impl GpuLight {
    pub fn position(&self) -> Vec3 {
        Vec3::from_slice(&self.position_near[..3])
    }

    pub fn far(&self) -> f32 {
        self.color_far[3]
    }

    pub fn color(&self) -> Vec3 {
        Vec3::from_slice(&self.color_far[..3])
    }

    /// How bright it is: the strongest positive part of its colour.
    pub fn brightness(&self) -> f32 {
        self.color().max_element().max(0.0)
    }
}

/// The grid of cells that list the lights reaching them.
#[derive(Debug, Clone, Default)]
pub struct Grid {
    pub origin: Vec3,
    pub cell: f32,
    pub dims: [u32; 3],
    /// Per cell (x fastest, then y, then z): where its lights start in
    /// `indices`, and how many there are.
    pub cells: Vec<[u32; 2]>,
    pub indices: Vec<u32>,
}

/// What building the lights left out or cut, for the log.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
    pub lights: usize,
    /// Left out for reaching very far.
    pub too_far: usize,
    pub cells: usize,
    pub entries: usize,
    pub fullest_cell: usize,
    /// Cell entries dropped for exceeding [`MAX_PER_CELL`].
    pub cut: usize,
}

#[derive(Debug, Clone, Default)]
pub struct LevelLights {
    pub lights: Vec<GpuLight>,
    pub grid: Grid,
    pub stats: Stats,
}

impl LevelLights {
    pub fn new(sectors: &[Sector]) -> LevelLights {
        let mut lights: Vec<GpuLight> = Vec::new();
        let mut by_ptr: HashMap<r3_data::level::memory::Ptr, usize> = HashMap::new();
        let mut too_far = 0;
        for s in sectors {
            // Skip virtual graphic/sky backdrop sectors (they duplicate real-room
            // lights, e.g. 82/83 duplicates in `Flash_20` sector 4 & 434 in `Wood_10`).
            if s.is_virtual {
                continue;
            }
            let (lo, hi) = (Vec3::from(s.border.0), Vec3::from(s.border.1));
            if !lo.cmple(hi).all() {
                continue;
            }
            // the sector's box is only roughly the room: a unit more
            let (s_lo, s_hi) = (lo - Vec3::ONE, hi + Vec3::ONE);
            for l in &s.lights {
                if !matches!(l.kind, LightKind::Spherical | LightKind::Hotspot | LightKind::Other(7)) {
                    continue;
                }
                let color = Vec3::new(l.color[0], l.color[1], l.color[2]);
                let far = l.far.max(l.near);
                if color == Vec3::ZERO || far < 0.1 {
                    continue;
                }
                let max_range = if l.object_lighted & 0x01 != 0 { MAX_STATIC_RANGE } else { MAX_RANGE };
                if far > max_range {
                    too_far += 1;
                    continue;
                }
                // Deduplicate CPA lights shared across adjacent real sectors by unioning
                // their sector boxes so overlapping doorways are never double-lit.
                if let Some(&idx) = by_ptr.get(&l.at) {
                    let g = &mut lights[idx];
                    g.lo_intensity[0] = g.lo_intensity[0].min(s_lo.x);
                    g.lo_intensity[1] = g.lo_intensity[1].min(s_lo.y);
                    g.lo_intensity[2] = g.lo_intensity[2].min(s_lo.z);
                    if l.on {
                        g.lo_intensity[3] = 1.0;
                    }
                    g.hi[0] = g.hi[0].max(s_hi.x);
                    g.hi[1] = g.hi[1].max(s_hi.y);
                    g.hi[2] = g.hi[2].max(s_hi.z);
                    continue;
                }
                let p = l.transform.position();
                by_ptr.insert(l.at, lights.len());
                lights.push(GpuLight {
                    position_near: [p[0], p[1], p[2], l.near.max(0.0)],
                    color_far: [color.x, color.y, color.z, far],
                    lo_intensity: [s_lo.x, s_lo.y, s_lo.z, if l.on { 1.0 } else { 0.0 }],
                    hi: [s_hi.x, s_hi.y, s_hi.z, 0.0],
                });
            }
        }
        // the brightest first: they are the ones a crowded cell keeps
        lights.sort_by(|a, b| b.brightness().total_cmp(&a.brightness()));
        let (grid, mut stats) = build_grid(&lights);
        stats.lights = lights.len();
        stats.too_far = too_far;
        LevelLights { lights, grid, stats }
    }

    /// Chooses which lights cast shadows from the eye's place. `current` holds
    /// the light in each slot now; a light that still qualifies keeps its slot
    /// (a shadow map is expensive to make), and the others go to free slots.
    pub fn choose_shadowed(&self, eye: Vec3, current: &[Option<u32>]) -> Vec<Option<u32>> {
        let slots = current.len();
        let mut ranked: Vec<(f32, u32)> = Vec::new();
        for (i, l) in self.lights.iter().enumerate() {
            let dist = eye.distance(l.position());
            if l.lo_intensity[3] <= 0.0 || l.brightness() < 0.15 || dist > l.far() + SHADOW_REACH {
                continue;
            }
            // the light whose volume the eye is nearest to comes first; strong ones before weak
            let mut key = (dist - l.far() * 0.5).max(0.0) / l.brightness().clamp(0.3, 2.0).sqrt();
            // a light that has a shadow keeps it unless another clearly beats it
            if current.contains(&Some(i as u32)) {
                key *= 0.6;
            }
            ranked.push((key, i as u32));
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ranked.truncate(slots);
        let chosen: Vec<u32> = ranked.into_iter().map(|(_, i)| i).collect();
        let mut out: Vec<Option<u32>> = current.iter().map(|c| c.filter(|i| chosen.contains(i))).collect();
        for i in chosen {
            if !out.contains(&Some(i)) {
                if let Some(free) = out.iter_mut().find(|s| s.is_none()) {
                    *free = Some(i);
                }
            }
        }
        out
    }
}

fn build_grid(lights: &[GpuLight]) -> (Grid, Stats) {
    // where each light can reach: its sphere inside its sector's box
    let reach: Vec<Option<(Vec3, Vec3)>> = lights
        .iter()
        .map(|l| {
            let (p, far) = (l.position(), l.far());
            let lo = (p - Vec3::splat(far)).max(Vec3::from_slice(&l.lo_intensity[..3]));
            let hi = (p + Vec3::splat(far)).min(Vec3::from_slice(&l.hi[..3]));
            lo.cmple(hi).all().then_some((lo, hi))
        })
        .collect();
    let Some((lo, hi)) = reach.iter().flatten().copied().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))) else {
        return (Grid::default(), Stats::default());
    };
    let size = hi - lo;
    let mut cell = CELL;
    let dims_for = |cell: f32| (size / cell).floor().as_uvec3() + 1;
    while {
        let d = dims_for(cell);
        d.x as usize * d.y as usize * d.z as usize > MAX_CELLS
    } {
        cell *= 1.25;
    }
    let dims = dims_for(cell);
    let index = |c: glam::UVec3| (c.z as usize * dims.y as usize + c.y as usize) * dims.x as usize + c.x as usize;

    let mut lists: HashMap<usize, Vec<u32>> = HashMap::new();
    for (i, (l, r)) in lights.iter().zip(&reach).enumerate() {
        let Some((rlo, rhi)) = r else { continue };
        let (p, far) = (l.position(), l.far());
        let from = ((*rlo - lo) / cell).floor().as_uvec3().min(dims - 1);
        let to = ((*rhi - lo) / cell).floor().as_uvec3().min(dims - 1);
        for z in from.z..=to.z {
            for y in from.y..=to.y {
                for x in from.x..=to.x {
                    // only cells the light's sphere touches
                    let cell_lo = lo + glam::UVec3::new(x, y, z).as_vec3() * cell;
                    let nearest = p.clamp(cell_lo, cell_lo + Vec3::splat(cell));
                    if nearest.distance(p) < far {
                        lists.entry(index(glam::UVec3::new(x, y, z))).or_default().push(i as u32);
                    }
                }
            }
        }
    }

    let mut cells = vec![[0u32; 2]; dims.x as usize * dims.y as usize * dims.z as usize];
    let mut indices = Vec::new();
    let mut stats = Stats { cells: cells.len(), ..Stats::default() };
    let mut keys: Vec<usize> = lists.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let list = &lists[&k];
        // lights went in brightest first
        let kept = &list[..list.len().min(MAX_PER_CELL)];
        stats.cut += list.len() - kept.len();
        stats.fullest_cell = stats.fullest_cell.max(kept.len());
        cells[k] = [indices.len() as u32, kept.len() as u32];
        indices.extend_from_slice(kept);
    }
    stats.entries = indices.len();
    (Grid { origin: lo, cell, dims: dims.to_array(), cells, indices }, stats)
}

/// The directions the six faces of a light's shadow map look in, and their
/// "up": +X, -X, +Y, -Y, +Z, -Z (the shader picks the face the same way).
const FACES: [(Vec3, Vec3); 6] = [(Vec3::X, Vec3::Z), (Vec3::NEG_X, Vec3::Z), (Vec3::Y, Vec3::Z), (Vec3::NEG_Y, Vec3::Z), (Vec3::Z, Vec3::Y), (Vec3::NEG_Z, Vec3::Y)];

/// The six view-projections of a light's shadow map.
pub fn face_matrices(position: Vec3, far: f32) -> [Mat4; 6] {
    let projection = directx::perspective(FOV, 1.0, NEAR, far.max(NEAR * 2.0));
    FACES.map(|(direction, up)| projection * view::look_to_mat4(position, direction, up))
}

/// The face that sees the direction `d` (from the light); the shader picks
/// the face the same way.
#[cfg(test)]
pub fn face_of(d: Vec3) -> usize {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 { 0 } else { 1 }
    } else if a.y >= a.z {
        if d.y > 0.0 { 2 } else { 3 }
    } else if d.z > 0.0 {
        4
    } else {
        5
    }
}

/// Whether a box is at least partly in view of `m`.
pub fn box_in_view(m: &Mat4, lo: Vec3, hi: Vec3) -> bool {
    let mut outside = [true; 6];
    for k in 0..8 {
        let corner = Vec3::select(glam::BVec3::new(k & 1 != 0, k & 2 != 0, k & 4 != 0), hi, lo);
        let c = *m * corner.extend(1.0);
        let inside = [c.x >= -c.w, c.x <= c.w, c.y >= -c.w, c.y <= c.w, c.z >= 0.0, c.z <= c.w];
        for (o, i) in outside.iter_mut().zip(inside) {
            *o &= !i;
        }
    }
    !outside.iter().any(|&o| o)
}

/// Whether a box and a sphere touch.
pub fn box_touches_sphere(lo: Vec3, hi: Vec3, centre: Vec3, radius: f32) -> bool {
    centre.clamp(lo, hi).distance_squared(centre) <= radius * radius
}

/// What the shader reads about the lights as a whole.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GridUniform {
    /// xyz: the grid's low corner, w: a cell's width
    pub origin_cell: [f32; 4],
    pub dims: [u32; 4],
    /// x: how strongly the lights shine (0: off), y: the share of baked light that stays
    pub look: [f32; 4],
}

/// Which lights have a shadow map, and how to look into it, plus up to
/// [`MAX_DYNAMIC_LIGHTS`] real-time transient dynamic point lights.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SlotsUniform {
    /// Per slot: x the light's index, y 1 when its map is ready
    pub slots: [[f32; 4]; MAX_SLOTS],
    /// Per slot, six faces
    pub faces: [[[f32; 4]; 4]; MAX_SLOTS * 6],
    /// Transient dynamic lights: xyz = world position, w = reach radius (`<= 0` inactive).
    pub dyn_pos_radius: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
    /// Transient dynamic lights: rgb = HDR colour, w = intensity.
    pub dyn_color_intensity: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
}

impl SlotsUniform {
    pub const NONE: SlotsUniform = SlotsUniform {
        slots: [[0.0; 4]; MAX_SLOTS],
        faces: [[[0.0; 4]; 4]; MAX_SLOTS * 6],
        dyn_pos_radius: [[0.0; 4]; MAX_DYNAMIC_LIGHTS],
        dyn_color_intensity: [[0.0; 4]; MAX_DYNAMIC_LIGHTS],
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(at: Vec3, color: f32, near: f32, far: f32) -> GpuLight {
        GpuLight {
            position_near: [at.x, at.y, at.z, near],
            color_far: [color, color, color, far],
            lo_intensity: [-1000.0, -1000.0, -1000.0, 1.0],
            hi: [1000.0, 1000.0, 1000.0, 0.0],
        }
    }

    fn lights(list: Vec<GpuLight>) -> LevelLights {
        let (grid, stats) = build_grid(&list);
        LevelLights { lights: list, grid, stats }
    }

    /// The lights a point finds, the way the shader looks them up.
    fn at(l: &LevelLights, p: Vec3) -> Vec<u32> {
        let c = ((p - l.grid.origin) / l.grid.cell).floor();
        let d = Vec3::from_array(l.grid.dims.map(|d| d as f32));
        if c.cmplt(Vec3::ZERO).any() || c.cmpge(d).any() {
            return Vec::new();
        }
        let c = c.as_uvec3();
        let [start, count] = l.grid.cells[(c.z as usize * l.grid.dims[1] as usize + c.y as usize) * l.grid.dims[0] as usize + c.x as usize];
        l.grid.indices[start as usize..(start + count) as usize].to_vec()
    }

    #[test]
    fn a_cell_lists_the_lights_that_reach_it() {
        let l = lights(vec![light(Vec3::new(0.0, 0.0, 1.0), 1.0, 1.0, 5.0), light(Vec3::new(30.0, 0.0, 1.0), 1.0, 1.0, 5.0)]);
        assert_eq!(at(&l, Vec3::new(2.0, 1.0, 1.0)), vec![0]);
        assert_eq!(at(&l, Vec3::new(31.0, 0.0, 1.0)), vec![1]);
        // between them, and outside the grid, there are none
        assert!(at(&l, Vec3::new(15.0, 0.0, 1.0)).is_empty());
        assert!(at(&l, Vec3::new(-50.0, 0.0, 1.0)).is_empty());
    }

    #[test]
    fn a_light_is_in_every_cell_within_its_reach() {
        let p = Vec3::new(3.3, -2.1, 4.7);
        let l = lights(vec![light(p, 1.0, 1.0, 9.0)]);
        for k in 0..400 {
            let offset = Vec3::new(((k * 37) % 19) as f32 - 9.0, ((k * 53) % 19) as f32 - 9.0, ((k * 71) % 19) as f32 - 9.0) * 0.9;
            if offset.length() < 9.0 {
                assert_eq!(at(&l, p + offset), vec![0], "{offset}");
            }
        }
    }

    #[test]
    fn a_light_stays_inside_its_sectors_box() {
        let mut one = light(Vec3::new(0.0, 0.0, 1.0), 1.0, 1.0, 10.0);
        one.lo_intensity[..3].copy_from_slice(&[-2.0, -2.0, -2.0]);
        one.hi[..3].copy_from_slice(&[2.0, 2.0, 3.0]);
        let l = lights(vec![one]);
        assert_eq!(at(&l, Vec3::new(1.0, 1.0, 1.0)), vec![0]);
        // the grid covers only the box: past a wall there is nothing
        assert!(at(&l, Vec3::new(8.0, 0.0, 1.0)).is_empty());
    }

    #[test]
    fn a_crowded_cell_keeps_the_brightest_lights() {
        let mut list: Vec<GpuLight> = (0..MAX_PER_CELL + 8).map(|k| light(Vec3::new(0.1 * k as f32, 0.0, 0.0), 0.2 + k as f32 * 0.01, 1.0, 6.0)).collect();
        list.sort_by(|a, b| b.brightness().total_cmp(&a.brightness()));
        let l = lights(list);
        let found = at(&l, Vec3::ZERO);
        assert_eq!(found.len(), MAX_PER_CELL);
        assert!(l.stats.cut >= 8);
        // the dropped ones are the dimmest
        assert!(found.iter().all(|&i| (i as usize) < MAX_PER_CELL));
    }

    #[test]
    fn a_huge_level_gets_wider_cells_not_a_huge_grid() {
        let wide = |mut l: GpuLight| {
            l.lo_intensity[..3].copy_from_slice(&[-10000.0; 3]);
            l.hi[..3].copy_from_slice(&[10000.0; 3]);
            l
        };
        let l = lights(vec![wide(light(Vec3::new(0.0, 0.0, 0.0), 1.0, 1.0, 5.0)), wide(light(Vec3::new(4000.0, 4000.0, 400.0), 1.0, 1.0, 5.0))]);
        assert!(l.grid.cells.len() <= MAX_CELLS);
        assert!(l.grid.cell > CELL);
        assert_eq!(at(&l, Vec3::new(4000.0, 4001.0, 400.0)), vec![1]);
    }

    #[test]
    fn no_lights_make_an_empty_grid() {
        let l = lights(Vec::new());
        assert!(l.grid.cells.is_empty() && l.lights.is_empty());
        assert!(l.choose_shadowed(Vec3::ZERO, &[None; 3]).iter().all(|s| s.is_none()));
    }

    #[test]
    fn the_nearest_lights_get_the_shadows_and_keep_them() {
        let l = lights(vec![
            light(Vec3::new(2.0, 0.0, 0.0), 1.0, 2.0, 8.0),
            light(Vec3::new(20.0, 0.0, 0.0), 1.0, 2.0, 8.0),
            light(Vec3::new(500.0, 0.0, 0.0), 1.0, 2.0, 8.0),
            light(Vec3::new(1.0, 1.0, 0.0), 0.05, 2.0, 8.0),
        ]);
        let slots = l.choose_shadowed(Vec3::ZERO, &[None, None, None]);
        let used: Vec<u32> = slots.iter().flatten().copied().collect();
        // the far one and the nearly dark one are out
        let mut sorted = used.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1]);
        // moving a little changes nothing: the lights stay in their slots
        let again = l.choose_shadowed(Vec3::new(1.0, 0.0, 0.0), &slots);
        assert_eq!(again, slots);
        // when the eye moves away from one, its slot goes to a better light
        let moved = l.choose_shadowed(Vec3::new(500.0, 0.0, 0.0), &slots);
        assert_eq!(moved.iter().flatten().copied().collect::<Vec<_>>(), vec![2]);
    }

    #[test]
    fn a_light_that_is_off_has_no_shadow() {
        let mut off = light(Vec3::ZERO, 1.0, 2.0, 8.0);
        off.lo_intensity[3] = 0.0;
        let l = lights(vec![off]);
        assert!(l.choose_shadowed(Vec3::ZERO, &[None]).iter().all(|s| s.is_none()));
    }

    #[test]
    fn every_direction_lands_in_its_face() {
        let p = Vec3::new(5.0, -3.0, 2.0);
        let faces = face_matrices(p, 20.0);
        for k in 0..600u32 {
            // directions spread over the sphere
            let t = (k as f32 + 0.5) / 600.0;
            let (z, a) = (1.0 - 2.0 * t, k as f32 * 2.399963);
            let r = (1.0 - z * z).sqrt();
            let d = Vec3::new(r * a.cos(), r * a.sin(), z);
            let c = faces[face_of(d)] * (p + d * 6.0).extend(1.0);
            let n = c.truncate() / c.w;
            assert!(n.x.abs() <= 1.0 && n.y.abs() <= 1.0 && n.z > 0.0 && n.z < 1.0, "{d}: {n}");
        }
    }

    #[test]
    fn a_face_overlaps_its_neighbours_a_little() {
        // a point just past the seam of a face is still seen by it, for soft edges
        let p = Vec3::ZERO;
        let faces = face_matrices(p, 20.0);
        let on_seam = Vec3::new(5.0, 5.1, 0.0);
        assert_eq!(face_of(on_seam), 2);
        let c = faces[0] * on_seam.extend(1.0);
        assert!(c.w > 0.0 && (c.x / c.w).abs() <= 1.0 && (c.y / c.w).abs() <= 1.0);
    }

    #[test]
    fn boxes_are_tested_against_a_view_and_a_sphere() {
        let faces = face_matrices(Vec3::ZERO, 20.0);
        // in front of +X, within reach
        assert!(box_in_view(&faces[0], Vec3::new(5.0, -1.0, -1.0), Vec3::new(6.0, 1.0, 1.0)));
        // behind it
        assert!(!box_in_view(&faces[0], Vec3::new(-6.0, -1.0, -1.0), Vec3::new(-5.0, 1.0, 1.0)));
        // beyond the far plane
        assert!(!box_in_view(&faces[0], Vec3::new(30.0, -1.0, -1.0), Vec3::new(31.0, 1.0, 1.0)));
        assert!(box_touches_sphere(Vec3::new(5.0, 0.0, 0.0), Vec3::new(6.0, 1.0, 1.0), Vec3::ZERO, 5.5));
        assert!(!box_touches_sphere(Vec3::new(5.0, 0.0, 0.0), Vec3::new(6.0, 1.0, 1.0), Vec3::ZERO, 4.5));
    }

    #[test]
    fn the_uniforms_match_the_shader() {
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<GridUniform>(), 48);
        assert_eq!(
            std::mem::size_of::<SlotsUniform>(),
            MAX_SLOTS * 16 + MAX_SLOTS * 6 * 64 + MAX_DYNAMIC_LIGHTS * 32
        );
        // the shader has the same numbers written out
        let shader = include_str!("level.wgsl");
        assert!(shader.contains(&format!("array<vec4<f32>, {MAX_SLOTS}>")) && shader.contains(&format!("array<mat4x4<f32>, {}>", MAX_SLOTS * 6)));
        assert!(shader.contains(&format!("dyn_pos_radius: array<vec4<f32>, {MAX_DYNAMIC_LIGHTS}>")));
        assert!(shader.contains(&format!("{MAP_SIZE}.0")) && shader.contains(&format!("{NEAR}")));
    }

    /// Every level's lights make a grid within the limits (skipped without an install).
    #[test]
    fn every_level_builds_a_sane_grid() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else {
            eprintln!("no installed game found, skipping");
            return;
        };
        let mut worst = Stats::default();
        for name in r3_data::level::level_names(&dir).unwrap() {
            let level = r3_data::level::Level::load(&dir, &name).unwrap();
            let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
            let l = LevelLights::new(&sectors);
            let s = l.stats;
            eprintln!(
                "{name:12} lights {:4} (left out {:3}) cells {:7} cell {:4.1} entries {:6} fullest {:2} cut {:5}",
                s.lights, s.too_far, s.cells, l.grid.cell, s.entries, s.fullest_cell, s.cut
            );
            assert!(s.cells <= MAX_CELLS && s.fullest_cell <= MAX_PER_CELL);
            assert_eq!(l.grid.cells.len(), s.cells);
            assert!(l.grid.cells.iter().all(|&[start, count]| (start + count) as usize <= l.grid.indices.len()));
            assert!(l.grid.indices.iter().all(|&i| (i as usize) < l.lights.len()));
            worst.entries = worst.entries.max(s.entries);
            worst.cells = worst.cells.max(s.cells);
        }
        eprintln!("most cells {}, most entries {}", worst.cells, worst.entries);
    }

    #[test]
    fn flash_20_excludes_virtual_sector_duplicates_and_keeps_tower_room_bright() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else {
            return;
        };
        let level = r3_data::level::Level::load(&dir, "Flash_20").unwrap();
        let sectors = Sector::read_all(&level.memory, &level.scene).unwrap();
        let ll = LevelLights::new(&sectors);
        let raw_point_lights: usize = sectors
            .iter()
            .flat_map(|s| &s.lights)
            .filter(|l| matches!(l.kind, LightKind::Spherical | LightKind::Hotspot | LightKind::Other(7)))
            .count();
        assert!(
            ll.lights.len() + 80 < raw_point_lights,
            "virtual/duplicate lights must be excluded in Flash_20 (deduped={}, raw={raw_point_lights})",
            ll.lights.len()
        );
        let char_lighting = super::super::lighting::Lighting::new(&sectors);
        let at_ray = char_lighting.at(Vec3::new(124.0, -201.0, -105.5));
        let top = at_ray.shade(Vec3::new(124.0, -201.0, -105.5), Vec3::Z);
        let side = at_ray.shade(Vec3::new(124.0, -201.0, -105.5), Vec3::X);
        assert!(top.x > 0.85 && side.x > 0.25, "Flash_20 tower room must light Rayman properly (top={top:?}, side={side:?})");
        let sun = super::super::lighting::sun_of(&at_ray);
        assert!(sun.travel.z < -0.90, "Flash_20 tower room sun must shine downward from overhead key light (sun={:?})", sun.travel);
    }
}
