//! Level geometry: the static objects of a level (IPO nodes in the scene
//! graph), their meshes, materials and baked lighting.
//!
//! The chain from a scene node to triangles (Rayman 3 PC layouts):
//!
//! ```text
//! IPO data:        ptr physical object, ptr radiosity, u32, ptr portal camera, 3 × u32, 0x32 name
//! physical object: ptr visual set, ptr collide set, ptr visual bounds, ptr collide bounds
//! visual set:      u32, u16 LOD count, u16 kind (0 mesh, 1 patched mesh),
//!                  ptr LOD distances (f32 each), ptr LOD data (ptr each), u32, u32
//! mesh:            ptr vertices, ptr normals, ptr blend weights, u32,
//!                  ptr element types (u16 each), ptr elements (ptr each), u32,
//!                  ptr parallel boxes, u32 look-at mode, u16 vertex count,
//!                  u16 element count, u16, u16 box count, f32 radius,
//!                  3 × f32 centre, u32, u32, u16, 0x32 name
//!                  vertices and normals are 3 × f32 each; blend weights are
//!                  4 × ptr to one f32 per vertex
//! element type 1:  ptr material, u16 triangle count, u16 UV count,
//!                  u16 UV map count, i16 lightmap, ptr triangles (3 × u16),
//!                  ptr UV indices (per map: 3 × u16 per triangle),
//!                  ptr face normals, ptr UVs (2 × f32), u32, u32, ...
//! material:        u32 flags, 4 × (4 × f32) ambient, diffuse, specular, colour,
//!                  u32, ptr animated textures, ptr current, u16 count, u16, u32,
//!                  u8, u8, u8 properties, u8, u32, u32, u32 texture count,
//!                  4 × 0x48-byte texture layers (a null texture ends them)
//! texture layer:   ptr texture, u8 operation, u8 shading, u8 UV map,
//!                  u8 scroll flags, i32 properties (1 repeat U, 2 repeat V,
//!                  4 mirror X, 8 mirror Y), 2 × i32, f32 scroll U, f32 scroll V,
//!                  f32 rotation speed, f32 rotation direction, 2 × i32,
//!                  2 × f32 current scroll, 4 × i32, u32 blend weight index
//! animated texture: ptr texture, f32 duration, ptr next
//! radiosity:       u32 LOD count, ptr LODs; LOD: u32 colour count, ptr colours;
//!                  colour: 4 × i16, 256 = full intensity (values above
//!                  are brighter than the texture, below 0 occur)
//! ```
//!
//! Positions are in the engine's axes: Z is up.

use std::collections::HashMap;

use super::memory::{Cursor, Memory, Ptr};
use super::scene::{NodeId, NodeKind, Scene};
use super::Level;
use crate::{Error, Result};

/// A 4×4 matrix by column.
pub type Mat4 = [[f32; 4]; 4];

pub const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0; 4]; 4];
    for (c, col) in out.iter_mut().enumerate() {
        for (r, v) in col.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

pub fn transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0; 3];
    for (r, v) in out.iter_mut().enumerate() {
        *v = m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
    }
    out
}

impl Scene {
    /// A node's transformation in world space: its own times its parents'.
    pub fn world_transform(&self, id: NodeId) -> Mat4 {
        let mut m = self.nodes[id].transform.map_or(IDENTITY, |t| t.columns);
        let mut at = self.nodes[id].parent;
        let mut steps = 0;
        while let (Some(p), true) = (at, steps < 64) {
            if let Some(t) = self.nodes[p].transform {
                m = mul(&t.columns, &m);
            }
            at = self.nodes[p].parent;
            steps += 1;
        }
        m
    }
}

/// A triangle list with one material.
#[derive(Debug, Clone)]
pub struct Part {
    pub material: Option<Ptr>,
    /// Vertex indices into the mesh.
    pub triangles: Vec<[u16; 3]>,
    /// For each UV map, the UV index of each triangle's corners.
    pub uv_maps: Vec<Vec<[u16; 3]>>,
    pub uvs: Vec<[f32; 2]>,
    /// Lightmap slot, -1 for none.
    pub lightmap: i16,
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub at: Ptr,
    pub name: String,
    /// Non-zero for meshes that turn to face the camera.
    pub look_at: u32,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Per-vertex weights that blend texture layers into each other.
    pub blend_weights: [Option<Vec<f32>>; 4],
    pub parts: Vec<Part>,
    /// Bones and per-vertex weights of a skinned (character) mesh.
    pub deform: Option<DeformSet>,
    /// Element types that aren't read (3 sprites).
    pub other_elements: Vec<u16>,
}

/// A skinned mesh's bones (element type 13 or 15):
///
/// ```text
/// deform set:  ptr weights, ptr bones, u16 weight count, u8 bone count, u8
/// weights:     per entry: ptr list, u16 vertex, u8 count, u8
///              list: count × (u16 weight (65535 = 1), u8 bone, u8)
/// bones:       per bone (0x38): 3 × f32 position, 9 × f32 (three columns),
///              f32, u16, u8 index, u8
/// ```
///
/// Bone 0 is the mesh itself; file bone k is bone k + 1. A bone's matrix
/// takes mesh space to the bone's space (the inverse of its rest pose).
/// Vertices without a weight entry follow bone 0.
#[derive(Debug, Clone)]
pub struct DeformSet {
    /// Index 0 is the identity.
    pub bones: Vec<Mat4>,
    /// Per vertex: up to four (bone, weight), weights summing to 1.
    pub weights: Vec<Vec<(u8, f32)>>,
}

impl DeformSet {
    pub fn read(mem: &Memory, at: Ptr, num_vertices: usize) -> Result<DeformSet> {
        let mut c = mem.cursor(at);
        let weights_at = c.ptr()?;
        let bones_at = c.ptr()?;
        let num_weights = c.u16()? as usize;
        let num_bones = c.u8()? as usize;
        let mut bones = vec![IDENTITY];
        if let Some(b) = bones_at {
            let mut b = mem.cursor(b);
            for _ in 0..num_bones {
                let pos = [b.f32()?, b.f32()?, b.f32()?];
                let mut cols = [[0.0; 4]; 4];
                for col in cols.iter_mut().take(3) {
                    *col = [b.f32()?, b.f32()?, b.f32()?, 0.0];
                }
                cols[3] = [pos[0], pos[1], pos[2], 1.0];
                b.skip(4 + 2 + 2)?;
                bones.push(cols);
            }
        }
        let mut weights = vec![vec![(0u8, 1.0f32)]; num_vertices];
        if let Some(w) = weights_at {
            let mut w = mem.cursor(w);
            for _ in 0..num_weights {
                let list = w.ptr()?;
                let vertex = w.u16()? as usize;
                let count = w.u8()? as usize;
                w.u8()?;
                let (Some(list), true) = (list, vertex < num_vertices) else { continue };
                let mut l = mem.cursor(list);
                let mut entries = Vec::with_capacity(count + 1);
                let mut total = 0.0;
                for _ in 0..count {
                    let weight = l.u16()? as f32 / 65535.0;
                    let bone = l.u8()?;
                    l.u8()?;
                    if (bone as usize) < bones.len() {
                        entries.push((bone, weight));
                        total += weight;
                    }
                }
                // whatever is left follows the mesh
                if total < 1.0 {
                    entries.push((0, 1.0 - total));
                }
                entries.sort_by(|a, b| b.1.total_cmp(&a.1));
                entries.truncate(4);
                let sum: f32 = entries.iter().map(|e| e.1).sum();
                if sum > 0.0 {
                    for e in &mut entries {
                        e.1 /= sum;
                    }
                    weights[vertex] = entries;
                }
            }
        }
        Ok(DeformSet { bones, weights })
    }
}

impl Mesh {
    pub fn read(mem: &Memory, at: Ptr) -> Result<Mesh> {
        let mut c = mem.cursor(at);
        let vertices_at = c.ptr()?;
        let normals_at = c.ptr()?;
        let blend_at = c.ptr()?;
        c.u32()?;
        let types_at = c.ptr()?;
        let elements_at = c.ptr()?;
        c.u32()?;
        c.ptr()?; // parallel boxes
        let look_at = c.u32()?;
        let num_vertices = c.u16()? as usize;
        let num_elements = c.u16()? as usize;
        c.skip(2 + 2 + 16 + 4 + 4 + 2)?;
        let name = c.fixed_str(0x32)?;

        let vec3s = |p: Option<Ptr>| -> Result<Vec<[f32; 3]>> {
            let Some(p) = p else { return Ok(Vec::new()) };
            let mut v = mem.cursor(p);
            (0..num_vertices).map(|_| Ok([v.f32()?, v.f32()?, v.f32()?])).collect()
        };
        let vertices = vec3s(vertices_at)?;
        let normals = vec3s(normals_at)?;
        let mut blend_weights: [Option<Vec<f32>>; 4] = Default::default();
        if let Some(b) = blend_at {
            let mut list = mem.cursor(b);
            for slot in &mut blend_weights {
                if let Some(w) = list.ptr()? {
                    let mut w = mem.cursor(w);
                    *slot = Some((0..num_vertices).map(|_| w.f32()).collect::<Result<_>>()?);
                }
            }
        }

        let mut parts = Vec::new();
        let mut other_elements = Vec::new();
        let mut deform = None;
        if num_elements > 0 {
            let types_at = types_at.ok_or_else(|| Error::Format(format!("mesh {at}: elements without types")))?;
            let elements_at = elements_at.ok_or_else(|| Error::Format(format!("mesh {at}: no element table")))?;
            let mut types = mem.cursor(types_at);
            let mut elements = mem.cursor(elements_at);
            for _ in 0..num_elements {
                let kind = types.u16()?;
                let element = elements.ptr()?;
                match (kind, element) {
                    (1, Some(e)) => parts.push(read_part(&mut mem.cursor(e))?),
                    (13 | 15, Some(e)) => deform = Some(DeformSet::read(mem, e, num_vertices)?),
                    _ => other_elements.push(kind),
                }
            }
        }
        let mesh = Mesh { at, name, look_at, vertices, normals, blend_weights, parts, deform, other_elements };
        mesh.check()?;
        Ok(mesh)
    }

    /// Every index stays in range.
    fn check(&self) -> Result<()> {
        for p in &self.parts {
            if p.triangles.iter().flatten().any(|&i| i as usize >= self.vertices.len()) {
                return Err(Error::Format(format!("mesh {}: vertex index past {}", self.at, self.vertices.len())));
            }
            for map in &p.uv_maps {
                if map.iter().flatten().any(|&i| i as usize >= p.uvs.len()) {
                    return Err(Error::Format(format!("mesh {}: UV index past {}", self.at, p.uvs.len())));
                }
            }
        }
        Ok(())
    }
}

fn read_part(c: &mut Cursor) -> Result<Part> {
    let mem = c.memory();
    let material = c.ptr()?;
    let num_triangles = c.u16()? as usize;
    let num_uvs = c.u16()? as usize;
    let num_uv_maps = c.u16()? as usize;
    let lightmap = c.u16()? as i16;
    let triangles_at = c.ptr()?;
    let mapping_at = c.ptr()?;
    c.ptr()?; // face normals
    let uvs_at = c.ptr()?;

    let triples = |p: Option<Ptr>, count: usize| -> Result<Vec<[u16; 3]>> {
        let Some(p) = p else { return Ok(Vec::new()) };
        let mut t = mem.cursor(p);
        (0..count).map(|_| Ok([t.u16()?, t.u16()?, t.u16()?])).collect()
    };
    let triangles = triples(triangles_at, num_triangles)?;
    let mut uv_maps = Vec::with_capacity(num_uv_maps);
    if let Some(m) = mapping_at {
        for i in 0..num_uv_maps {
            uv_maps.push(triples(Some(m.add((i * num_triangles * 6) as u32)), num_triangles)?);
        }
    }
    let uvs = match uvs_at {
        Some(p) => {
            let mut u = mem.cursor(p);
            (0..num_uvs).map(|_| Ok([u.f32()?, u.f32()?])).collect::<Result<_>>()?
        }
        None => Vec::new(),
    };
    Ok(Part { material, triangles, uv_maps, uvs, lightmap })
}

/// How a texture layer repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Wrap {
    pub repeat_u: bool,
    pub repeat_v: bool,
    pub mirror_u: bool,
    pub mirror_v: bool,
}

#[derive(Debug, Clone)]
pub struct Layer {
    /// A [`super::TextureInfo`].
    pub texture: Ptr,
    pub operation: u8,
    pub shading: u8,
    pub uv_map: u8,
    pub scroll_flags: u8,
    pub properties: i32,
    /// Scrolling speed when the scroll flags enable it (2 for U, 4 for V).
    pub scroll: [f32; 2],
    pub blend_index: u32,
}

impl Layer {
    pub fn wrap(&self) -> Wrap {
        let p = self.properties;
        Wrap { repeat_u: p & 1 != 0, repeat_v: p & 2 != 0, mirror_u: p & 4 != 0, mirror_v: p & 8 != 0 }
    }

    /// True when the layer uses DirectX 8 camera-space normal sphere mapping
    /// (`Rayman3.exe` `0x47f8db`: `uv_map == 4` enables `D3DTSS_TCI_CAMERASPACENORMAL`
    /// with texture matrix `0.5 * N_cam + 0.5` for gems, crowns, bubbles, and chrome).
    pub fn is_sphere_mapped(&self) -> bool {
        self.uv_map == 4
    }

    /// Texture scrolling per second in U and V.
    pub fn scroll_speed(&self) -> [f32; 2] {
        [
            if self.scroll_flags & 2 != 0 { self.scroll[0] } else { 0.0 },
            if self.scroll_flags & 4 != 0 { self.scroll[1] } else { 0.0 },
        ]
    }
}

#[derive(Debug, Clone)]
pub struct Material {
    pub at: Ptr,
    pub flags: u32,
    pub ambient: [f32; 4],
    pub diffuse: [f32; 4],
    pub specular: [f32; 4],
    pub color: [f32; 4],
    pub properties: u8,
    pub layers: Vec<Layer>,
    /// Texture animation: textures with how long each shows, in tenths of a
    /// second (see [`ANIMATION_TIME_UNIT`]). It replaces the first layer's
    /// texture, starting with the first entry.
    pub animation: Vec<(Option<Ptr>, f32)>,
}

/// Seconds per unit of a texture animation frame's duration. Not confirmed
/// against the original: chosen from what the data implies (blinking eyes
/// shown 20 units open and 2 closed, flame sprites 1 unit per frame, a
/// cheering crowd 0.7), where a tenth of a second gives natural speeds.
pub const ANIMATION_TIME_UNIT: f32 = 0.1;

impl Material {
    pub fn read(mem: &Memory, at: Ptr) -> Result<Material> {
        let mut c = mem.cursor(at);
        let flags = c.u32()?;
        let mut vec4 = || -> Result<[f32; 4]> { Ok([c.f32()?, c.f32()?, c.f32()?, c.f32()?]) };
        let (ambient, diffuse, specular, color) = (vec4()?, vec4()?, vec4()?, vec4()?);
        c.u32()?;
        let anim_first = c.ptr()?;
        c.ptr()?; // current animation frame
        let anim_count = c.u16()?;
        c.skip(2 + 4 + 2)?;
        let properties = c.u8()?;
        c.skip(1 + 4 + 4 + 4)?;
        let mut layers = Vec::new();
        for _ in 0..4 {
            let slot = c.pos();
            let Some(texture) = c.ptr()? else { break };
            let (operation, shading, uv_map, scroll_flags) = (c.u8()?, c.u8()?, c.u8()?, c.u8()?);
            let properties = c.i32()?;
            c.skip(8)?;
            let scroll = [c.f32()?, c.f32()?];
            c.skip(8 + 8 + 8 + 16)?;
            let blend_index = c.u32()?;
            debug_assert_eq!(c.pos().offset - slot.offset, 0x48);
            layers.push(Layer { texture, operation, shading, uv_map, scroll_flags, properties, scroll, blend_index });
        }
        let mut animation = Vec::new();
        let mut next = anim_first;
        for _ in 0..anim_count {
            let Some(at) = next else { break };
            let mut a = mem.cursor(at);
            let texture = a.ptr()?;
            let time = a.f32()?;
            animation.push((texture, time));
            next = a.ptr()?;
        }
        Ok(Material { at, flags, ambient, diffuse, specular, color, properties, layers, animation })
    }

    /// The material's transparency flag: its textures' alpha is used.
    pub fn is_transparent(&self) -> bool {
        self.flags & (1 << 3) != 0
    }

    pub fn culls_back_faces(&self) -> bool {
        self.flags & (1 << 10) != 0
    }

    /// The texture animation is held on its current frame.
    pub fn animation_locked(&self) -> bool {
        self.properties & 1 != 0
    }
}

/// Baked per-vertex lighting of a static object, for each of its LODs, as
/// read: 1.0 is full intensity, values outside 0..1 occur.
pub fn read_radiosity(mem: &Memory, at: Ptr) -> Result<Vec<Vec<[f32; 4]>>> {
    let mut c = mem.cursor(at);
    let num_lods = c.u32()?;
    let Some(lods) = c.ptr()? else { return Ok(Vec::new()) };
    let mut l = mem.cursor(lods);
    let mut out = Vec::with_capacity(num_lods as usize);
    for _ in 0..num_lods {
        let n = l.u32()?;
        let colors = match l.ptr()? {
            Some(p) => {
                let mut k = mem.cursor(p);
                (0..n)
                    .map(|_| {
                        let mut v = [0.0; 4];
                        for x in &mut v {
                            *x = k.u16()? as i16 as f32 / 256.0;
                        }
                        Ok(v)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            None => Vec::new(),
        };
        out.push(colors);
    }
    Ok(out)
}

/// One placed static object.
#[derive(Debug, Clone)]
pub struct Instance {
    pub node: NodeId,
    pub transform: Mat4,
    pub mesh: Ptr,
    /// Baked lighting per vertex, when the object has it.
    pub colors: Option<Vec<[f32; 4]>>,
    /// Set when this IPO (or an ancestor Sector) has CPA draw flag bit 23
    /// (`0x0080_0000`, reflection-only geometry such as `Flash_30`'s mirror-
    /// revealed invisible platforms or `intro_15` Sector 269 reflection proxies).
    pub reflection_only: bool,
    /// Set when this IPO (or an ancestor Sector) has CPA draw flag bit 24
    /// (`0x0100_0000`, hidden in planar mirror reflections, e.g. `Flash_30`
    /// Sector 121's jump-through illusory wall `node=122` hiding the exit room).
    pub no_reflection: bool,
}

/// All static geometry of a level, ready to draw.
#[derive(Debug, Default)]
pub struct StaticGeometry {
    pub instances: Vec<Instance>,
    pub meshes: HashMap<Ptr, Mesh>,
    pub materials: HashMap<Ptr, Material>,
    /// Static objects whose visual set isn't a plain mesh (patched meshes).
    pub skipped: usize,
}

/// Super-object draw flag bit 23 (`0x0080_0000`, stored inverted in the file
/// and un-inverted in [`super::scene::Node::draw_flags`]): geometry built as a
/// low-detail proxy solely for planar mirror reflections (such as `intro_15`'s
/// virtual `Sector 269` overlapping `Sector 158`, or `Flash_30`'s invisible
/// mirror-room platforms).
const DRAW_FLAG_REFLECTION_ONLY: u32 = 0x0080_0000;

/// Super-object draw flag bit 24 (`0x0100_0000`): geometry excluded from planar
/// mirror reflections (such as `Flash_30` Sector 121's illusory jump-through wall
/// `node=122`, which vanishes in the mirror floor to reveal the secret exit).
const DRAW_FLAG_NO_REFLECTION: u32 = 0x0100_0000;

fn ancestor_has_draw_flag(scene: &Scene, mut id: NodeId, flag: u32) -> bool {
    for _ in 0..64 {
        let n = &scene.nodes[id];
        if n.draw_flags != !0 && n.draw_flags & flag != 0 {
            return true;
        }
        match n.parent {
            Some(p) => id = p,
            None => break,
        }
    }
    false
}

impl StaticGeometry {
    /// Reads every static object (IPO) in the level's scene graph, with the
    /// most detailed LOD of each, tagging reflection-only and no-reflection draws.
    pub fn read(level: &Level) -> Result<StaticGeometry> {
        let mem = &level.memory;
        let mut out = StaticGeometry::default();
        for (id, node) in level.scene.nodes.iter().enumerate() {
            if !matches!(node.kind, NodeKind::Ipo | NodeKind::Ipo2) {
                continue;
            }
            let reflection_only = ancestor_has_draw_flag(&level.scene, id, DRAW_FLAG_REFLECTION_ONLY);
            let no_reflection = ancestor_has_draw_flag(&level.scene, id, DRAW_FLAG_NO_REFLECTION);
            let Some(data) = node.data else { continue };
            let mut ipo = mem.cursor(data);
            let physical = ipo.ptr()?;
            let radiosity = ipo.ptr()?;
            let Some(physical) = physical else { continue };
            let Some(visual_set) = mem.cursor(physical).ptr()? else { continue };
            let mut vs = mem.cursor(visual_set);
            vs.u32()?;
            let num_lods = vs.u16()?;
            let kind = vs.u16()?;
            if num_lods == 0 {
                continue;
            }
            if kind != 0 {
                out.skipped += 1;
                continue;
            }
            vs.ptr()?; // LOD distances
            let Some(lod_table) = vs.ptr()? else { continue };
            let Some(mesh_at) = mem.cursor(lod_table).ptr()? else { continue };
            if !out.meshes.contains_key(&mesh_at) {
                let mesh = Mesh::read(mem, mesh_at)?;
                for m in mesh.parts.iter().filter_map(|p| p.material) {
                    if !out.materials.contains_key(&m) {
                        out.materials.insert(m, Material::read(mem, m)?);
                    }
                }
                out.meshes.insert(mesh_at, mesh);
            }
            let colors = match radiosity {
                Some(r) => read_radiosity(mem, r)?.into_iter().next(),
                None => None,
            };
            let vertex_count = out.meshes[&mesh_at].vertices.len();
            let colors = colors.filter(|c| c.len() >= vertex_count);
            out.instances.push(Instance {
                node: id,
                transform: level.scene.world_transform(id),
                mesh: mesh_at,
                colors,
                reflection_only,
                no_reflection,
            });
        }
        Ok(out)
    }

    pub fn triangle_count(&self) -> usize {
        self.instances
            .iter()
            .filter(|i| !i.reflection_only)
            .map(|i| self.meshes[&i.mesh].parts.iter().map(|p| p.triangles.len()).sum::<usize>())
            .sum()
    }

    /// The bounds of all instances' vertices in world space.
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut b: Option<([f32; 3], [f32; 3])> = None;
        for inst in &self.instances {
            if inst.reflection_only {
                continue;
            }
            for v in &self.meshes[&inst.mesh].vertices {
                let p = transform_point(&inst.transform, *v);
                let (lo, hi) = b.get_or_insert((p, p));
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        b
    }
}
