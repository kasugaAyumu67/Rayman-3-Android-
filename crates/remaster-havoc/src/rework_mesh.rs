//! Reworked 3D meshes (`rework/meshes/`): automated & external `.obj` overrides
//! for characters, repeated props, and static level meshes.
//!
//! Because CPA memory pointers vary between levels even for identical reused
//! props (crates, barrels, Hoodlums, gems, torches, pillars), every mesh is
//! identified by a deterministic 32-bit FNV-1a content hash (`<slug>_<hash8>.obj`)
//! derived from its rest-pose vertex topology and material texture names.
//!
//! Dropping a reworked `.obj` anywhere under `<rework>/meshes/` (outside
//! `exported/`) automatically upgrades every instance of that mesh game-wide in
//! Modern mode while keeping Classic 2003 polygons and CPA collision (`r3-sim`)
//! 100% untouched. Skinned character meshes automatically inherit bone weights
//! via inverse-distance K-NN transfer from the original CPA rest pose, and static
//! level overrides automatically inherit baked radiosity lighting!

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use glam::Vec3;
use r3_data::level::character::Characters;
use r3_data::level::geometry::{Material, Mesh, StaticGeometry};
use r3_data::level::memory::Ptr;
use r3_data::level::{Level, TextureInfo};

use crate::data::GameData;
use crate::rework::Rework;

/// A single material sub-part parsed from a reworked `.obj` file.
#[derive(Debug, Clone)]
pub struct ReworkedObjPart {
    /// Original CPA part index parsed from `usemtl part_<N>` (defaults to `0`).
    pub part_index: usize,
    /// Flat triangle corners: `(vertex_index, uv0)`.
    pub corners: Vec<(u32, [f32; 2])>,
}

/// Parsed, triangulated 3D mesh loaded from a reworked `.obj` override.
#[derive(Debug, Clone)]
pub struct ReworkedObjMesh {
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub parts: Vec<ReworkedObjPart>,
}

/// Read-only index of available mesh overrides under `<rework>/meshes/`.
#[derive(Debug, Clone, Default)]
pub struct MeshReworkIndex {
    by_hash: HashMap<u32, PathBuf>,
}

impl MeshReworkIndex {
    /// Scans `meshes_dir` recursively (skipping `exported/`) for `*_HHHHHHHH.obj`
    /// override files. Missing directories simply produce an empty index.
    pub fn scan(meshes_dir: &Path) -> Self {
        let mut by_hash = HashMap::new();
        if meshes_dir.is_dir() {
            scan_dir(meshes_dir, &mut by_hash);
        }
        Self { by_hash }
    }

    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }

    pub fn len(&self) -> usize {
        self.by_hash.len()
    }

    /// Loads and parses the override `.obj` matching `hash`, if one exists.
    pub fn load(&self, hash: u32) -> Option<Result<ReworkedObjMesh, String>> {
        let path = self.by_hash.get(&hash)?;
        Some(read_obj(path))
    }
}

fn scan_dir(dir: &Path, out: &mut HashMap<u32, PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut sorted: Vec<_> = entries.flatten().collect();
    sorted.sort_by_key(|e| e.file_name());
    for entry in sorted {
        let path = entry.path();
        if path.is_dir() {
            // Never auto-load unedited originals exported into `rework/meshes/exported/`
            if path.file_name().is_some_and(|n| n.eq_ignore_ascii_case("exported")) {
                continue;
            }
            scan_dir(&path, out);
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj")) {
            if let Some(h) = extract_hash_from_filename(&path) {
                out.insert(h, path);
            }
        }
    }
}

/// Extracts an 8-character trailing hex hash from `<stem>_HHHHHHHH.obj` (or bare `HHHHHHHH.obj`).
pub fn extract_hash_from_filename(path: &Path) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    let hex = stem.rsplit('_').next().unwrap_or(stem);
    if hex.len() == 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

/// Deterministic content hash of a CPA `Mesh` (independent of per-level memory
/// pointers) so one reworked `.obj` upgrades every reused instance across all levels.
pub fn mesh_content_hash(level: &Level, mesh: &Mesh, materials: &HashMap<Ptr, Material>) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
    };
    feed(&(mesh.vertices.len() as u32).to_le_bytes());
    feed(&(mesh.parts.len() as u32).to_le_bytes());
    for &p in &mesh.vertices {
        for c in p {
            let q = (c * 1000.0).round() as i32;
            feed(&q.to_le_bytes());
        }
    }
    for part in &mesh.parts {
        feed(&(part.triangles.len() as u32).to_le_bytes());
        for tri in &part.triangles {
            for &vi in tri {
                feed(&vi.to_le_bytes());
            }
        }
        if let Some(mat) = part.material.and_then(|p| materials.get(&p)) {
            if let Some(layer) = mat.layers.first() {
                if let Ok(info) = TextureInfo::read(&level.memory, layer.texture) {
                    feed(info.name.to_ascii_lowercase().replace('\\', "/").as_bytes());
                }
            }
        }
    }
    h
}

/// Sanitizes a CPA mesh or family name into a clean filesystem slug.
fn slugify(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == '_' || ch == '-' || ch == ' ') && !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
        if out.len() >= 28 {
            break;
        }
    }
    let trimmed = out.trim_end_matches('_');
    if trimmed.is_empty() { fallback.to_owned() } else { trimmed.to_owned() }
}

/// Transfers skeletal skinning weights from the original CPA rest-pose vertices
/// onto arbitrary higher-resolution reworked vertices using inverse-distance K-NN
/// (K = 3), keeping exact weights when vertices coincide (`< 1e-4` units).
pub fn transfer_skin_weights(orig_verts: &[Vec3], orig_weights: &[Vec<(u8, f32)>], new_verts: &[Vec3]) -> Vec<Vec<(u8, f32)>> {
    if orig_verts.is_empty() || orig_weights.is_empty() {
        return Vec::new();
    }
    let n_orig = orig_verts.len().min(orig_weights.len());
    let mut result = Vec::with_capacity(new_verts.len());

    for &p in new_verts {
        let mut best: [(f32, usize); 3] = [(f32::INFINITY, 0); 3];
        for i in 0..n_orig {
            let d2 = orig_verts[i].distance_squared(p);
            if d2 < best[2].0 {
                best[2] = (d2, i);
                if best[2].0 < best[1].0 {
                    best.swap(1, 2);
                }
                if best[1].0 < best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
        // Coincident vertex: copy exact CPA weights with zero blur.
        if best[0].0 < 1e-8 {
            result.push(orig_weights[best[0].1].clone());
            continue;
        }
        let mut acc: HashMap<u8, f32> = HashMap::new();
        let mut inv_sum = 0.0f32;
        let max_d2 = (best[0].0 * 9.0).max(0.04);
        for &(d2, idx) in &best {
            if !d2.is_finite() || d2 > max_d2 {
                continue;
            }
            let w_dist = 1.0 / (d2.sqrt() + 1e-4);
            inv_sum += w_dist;
            for &(bone, bw) in &orig_weights[idx] {
                *acc.entry(bone).or_insert(0.0) += bw * w_dist;
            }
        }
        if inv_sum <= 0.0 || acc.is_empty() {
            result.push(orig_weights[best[0].1].clone());
            continue;
        }
        let mut pairs: Vec<(u8, f32)> = acc.into_iter().filter(|&(_, w)| w > 1e-4).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(4);
        let norm: f32 = pairs.iter().map(|&(_, w)| w).sum();
        if norm > 1e-6 {
            for (_, w) in &mut pairs {
                *w /= norm;
            }
        }
        result.push(pairs);
    }
    result
}

/// Transfers baked per-vertex radiosity colors from original static CPA vertices
/// onto reworked vertices via inverse-distance K-NN (K = 3).
pub fn transfer_vertex_colors(orig_verts: &[Vec3], orig_colors: &[[f32; 4]], new_verts: &[Vec3]) -> Vec<[f32; 4]> {
    if orig_verts.is_empty() || orig_colors.is_empty() {
        return vec![[1.0; 4]; new_verts.len()];
    }
    let n_orig = orig_verts.len().min(orig_colors.len());
    let mut out = Vec::with_capacity(new_verts.len());
    for &p in new_verts {
        let mut best: [(f32, usize); 3] = [(f32::INFINITY, 0); 3];
        for i in 0..n_orig {
            let d2 = orig_verts[i].distance_squared(p);
            if d2 < best[2].0 {
                best[2] = (d2, i);
                if best[2].0 < best[1].0 {
                    best.swap(1, 2);
                }
                if best[1].0 < best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
        if best[0].0 < 1e-8 {
            out.push(orig_colors[best[0].1]);
            continue;
        }
        let mut col = [0.0f32; 4];
        let mut w_sum = 0.0f32;
        let max_d2 = (best[0].0 * 9.0).max(0.09);
        for &(d2, idx) in &best {
            if !d2.is_finite() || d2 > max_d2 {
                continue;
            }
            let w = 1.0 / (d2.sqrt() + 1e-4);
            w_sum += w;
            for k in 0..4 {
                col[k] += orig_colors[idx][k] * w;
            }
        }
        if w_sum > 1e-6 {
            for c in &mut col {
                *c /= w_sum;
            }
            out.push(col);
        } else {
            out.push(orig_colors[best[0].1]);
        }
    }
    out
}

/// Parses a Wavefront `.obj` file into a triangulated [`ReworkedObjMesh`].
/// Preserves `usemtl part_<N>` part assignments, flips OBJ `V` back to top-down
/// UV convention (`1.0 - v`), and computes smooth normals if absent.
pub fn read_obj(path: &Path) -> Result<ReworkedObjMesh, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = BufReader::new(file);

    let mut raw_pos: Vec<Vec3> = Vec::new();
    let mut raw_uv: Vec<[f32; 2]> = Vec::new();
    let mut raw_norm: Vec<Vec3> = Vec::new();

    // Unique (pos_idx, norm_idx) vertices so hard split normals survive round-trip.
    let mut vert_map: HashMap<(usize, Option<usize>), u32> = HashMap::new();
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut has_explicit_normals = false;

    let mut parts_by_idx: HashMap<usize, Vec<(u32, [f32; 2])>> = HashMap::new();
    let mut active_part: usize = 0;

    let resolve_idx = |raw: i32, len: usize| -> Option<usize> {
        if raw > 0 {
            let idx = (raw - 1) as usize;
            (idx < len).then_some(idx)
        } else if raw < 0 {
            let back = (-raw) as usize;
            (back <= len).then(|| len - back)
        } else {
            None
        }
    };

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("{}: {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut it = trimmed.split_whitespace();
        let Some(tag) = it.next() else { continue };
        match tag {
            "v" => {
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                raw_pos.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let u: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                // OBJ uses bottom-up V; Remaster Havoc textures use top-down V.
                raw_uv.push([u, 1.0 - v]);
            }
            "vn" => {
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                raw_norm.push(Vec3::new(x, y, z).normalize_or(Vec3::Z));
                has_explicit_normals = true;
            }
            "usemtl" => {
                if let Some(name) = it.next() {
                    if let Some(num) = name.strip_prefix("part_").and_then(|s| s.split('_').next()).and_then(|s| s.parse::<usize>().ok()) {
                        active_part = num;
                    } else if let Ok(num) = name.parse::<usize>() {
                        active_part = num;
                    }
                }
            }
            "f" => {
                let mut poly: Vec<(u32, [f32; 2])> = Vec::with_capacity(4);
                for tok in it {
                    let mut segs = tok.split('/');
                    let vi_raw: i32 = match segs.next().and_then(|s| s.parse().ok()) {
                        Some(v) => v,
                        None => continue,
                    };
                    let Some(pi) = resolve_idx(vi_raw, raw_pos.len()) else { continue };
                    let uv = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.parse::<i32>().ok())
                        .and_then(|r| resolve_idx(r, raw_uv.len()))
                        .map_or([0.0, 0.0], |ti| raw_uv[ti]);
                    let ni = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.parse::<i32>().ok())
                        .and_then(|r| resolve_idx(r, raw_norm.len()));

                    let out_vi = *vert_map.entry((pi, ni)).or_insert_with(|| {
                        let id = vertices.len() as u32;
                        vertices.push(raw_pos[pi]);
                        normals.push(ni.map_or(Vec3::ZERO, |idx| raw_norm[idx]));
                        id
                    });
                    poly.push((out_vi, uv));
                }
                if poly.len() >= 3 {
                    let dst = parts_by_idx.entry(active_part).or_default();
                    for k in 1..poly.len() - 1 {
                        dst.push(poly[0]);
                        dst.push(poly[k]);
                        dst.push(poly[k + 1]);
                    }
                }
            }
            _ => {}
        }
    }

    if vertices.is_empty() || parts_by_idx.is_empty() {
        return Err(format!("{}: OBJ contains no triangle geometry", path.display()));
    }

    let mut part_keys: Vec<usize> = parts_by_idx.keys().copied().collect();
    part_keys.sort_unstable();
    let parts: Vec<ReworkedObjPart> = part_keys
        .into_iter()
        .map(|part_index| ReworkedObjPart { part_index, corners: parts_by_idx.remove(&part_index).unwrap_or_default() })
        .filter(|p| !p.corners.is_empty())
        .collect();

    if !has_explicit_normals || normals.iter().any(|n| n.length_squared() < 0.25) {
        let mut acc = vec![Vec3::ZERO; vertices.len()];
        for part in &parts {
            for tri in part.corners.chunks_exact(3) {
                let (a, b, c) = (tri[0].0 as usize, tri[1].0 as usize, tri[2].0 as usize);
                let fn_area = (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a]);
                acc[a] += fn_area;
                acc[b] += fn_area;
                acc[c] += fn_area;
            }
        }
        for (n, &a) in normals.iter_mut().zip(&acc) {
            if n.length_squared() < 0.25 {
                *n = a.normalize_or(Vec3::Z);
            }
        }
    }

    Ok(ReworkedObjMesh { vertices, normals, parts })
}

/// Writes a CPA `Mesh` to a Wavefront `.obj` + companion `.mtl` file ready for
/// automated headless Blender batch remeshing (`tools/batch_rework_meshes.py`).
pub fn export_mesh_obj(
    level: &Level,
    mesh: &Mesh,
    materials: &HashMap<Ptr, Material>,
    hash: u32,
    obj_path: &Path,
    rework: &Rework,
) -> Result<bool, String> {
    if obj_path.exists() {
        return Ok(false);
    }
    if let Some(dir) = obj_path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }

    let mtl_path = obj_path.with_extension("mtl");
    let mtl_name = mtl_path.file_name().and_then(|n| n.to_str()).unwrap_or("mesh.mtl");

    // Resolve each part's layer-0 texture path for metadata & MTL preview.
    let mut part_tex: Vec<Option<String>> = Vec::with_capacity(mesh.parts.len());
    for part in &mesh.parts {
        let tex = part
            .material
            .and_then(|p| materials.get(&p))
            .and_then(|m| m.layers.first())
            .and_then(|l| TextureInfo::read(&level.memory, l.texture).ok())
            .map(|info| info.name.to_ascii_lowercase().replace('\\', "/"));
        part_tex.push(tex);
    }

    // Write companion `.mtl` so Blender imports materials & texture links automatically.
    {
        let mut mw = BufWriter::new(File::create(&mtl_path).map_err(|e| format!("{}: {e}", mtl_path.display()))?);
        writeln!(mw, "# Remaster Havoc exported mesh materials (hash {:08x})", hash).map_err(|e| e.to_string())?;
        for (pi, tex_opt) in part_tex.iter().enumerate() {
            writeln!(mw, "newmtl part_{pi}").map_err(|e| e.to_string())?;
            writeln!(mw, "Kd 1.0 1.0 1.0").map_err(|e| e.to_string())?;
            if let Some(tex) = tex_opt {
                writeln!(mw, "# r3-texture: {tex}").map_err(|e| e.to_string())?;
                let png = rework.path_for("tex32_1.cnt", tex);
                if png.is_file() {
                    writeln!(mw, "map_Kd {}", png.display()).map_err(|e| e.to_string())?;
                }
            }
            writeln!(mw).map_err(|e| e.to_string())?;
        }
    }

    // Write atomic `.obj` via temp file + rename.
    let tmp = obj_path.with_extension("obj.part");
    let write_res = (|| -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(&tmp)?);
        writeln!(w, "# Remaster Havoc exported CPA mesh (Z-up)")?;
        writeln!(w, "# r3-mesh-hash: {:08x}", hash)?;
        if !mesh.name.is_empty() {
            writeln!(w, "# r3-mesh-name: {}", mesh.name)?;
        }
        writeln!(w, "# r3-skinned: {}", mesh.deform.is_some())?;
        writeln!(w, "mtllib {mtl_name}")?;
        writeln!(w, "o mesh_{:08x}", hash)?;

        for &[x, y, z] in &mesh.vertices {
            writeln!(w, "v {x:.6} {y:.6} {z:.6}")?;
        }

        let has_normals = mesh.normals.len() == mesh.vertices.len();
        if has_normals {
            for &[nx, ny, nz] in &mesh.normals {
                writeln!(w, "vn {nx:.6} {ny:.6} {nz:.6}")?;
            }
        }

        let mut uv_base: usize = 0;
        for (pi, part) in mesh.parts.iter().enumerate() {
            if part.triangles.is_empty() {
                continue;
            }
            if let Some(tex) = &part_tex[pi] {
                writeln!(w, "# part_{pi} texture: {tex}")?;
            }
            for &[u, v] in &part.uvs {
                // CPA stores bottom-up V matching OBJ directly.
                writeln!(w, "vt {u:.6} {v:.6}")?;
            }
            writeln!(w, "usemtl part_{pi}")?;
            let uv_map = part.material.and_then(|p| materials.get(&p)).and_then(|m| m.layers.first()).map(|l| l.uv_map as usize).unwrap_or(0);
            let map = (!part.uv_maps.is_empty()).then(|| &part.uv_maps[uv_map % part.uv_maps.len()]);

            for (ti, &[a, b, c]) in part.triangles.iter().enumerate() {
                let (v0, v1, v2) = (a as usize + 1, b as usize + 1, c as usize + 1);
                match (map, has_normals) {
                    (Some(m), true) => {
                        let (t0, t1, t2) = (uv_base + m[ti][0] as usize + 1, uv_base + m[ti][1] as usize + 1, uv_base + m[ti][2] as usize + 1);
                        writeln!(w, "f {v0}/{t0}/{v0} {v1}/{t1}/{v1} {v2}/{t2}/{v2}")?;
                    }
                    (Some(m), false) => {
                        let (t0, t1, t2) = (uv_base + m[ti][0] as usize + 1, uv_base + m[ti][1] as usize + 1, uv_base + m[ti][2] as usize + 1);
                        writeln!(w, "f {v0}/{t0} {v1}/{t1} {v2}/{t2}")?;
                    }
                    (None, true) => {
                        writeln!(w, "f {v0}//{v0} {v1}//{v1} {v2}//{v2}")?;
                    }
                    (None, false) => {
                        writeln!(w, "f {v0} {v1} {v2}")?;
                    }
                }
            }
            uv_base += part.uvs.len();
        }
        w.flush()
    })();

    match write_res.and_then(|()| fs::rename(&tmp, obj_path)) {
        Ok(()) => Ok(true),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(format!("{}: {e}", obj_path.display()))
        }
    }
}

#[derive(Debug, Default)]
pub struct MeshExportReport {
    pub levels: usize,
    pub written: usize,
    pub kept: usize,
    pub failed: Vec<String>,
}

/// CLI batch mesh exporter (`--export-meshes <level|all>`).
/// Exports unique dynamic object/character meshes and static level meshes into
/// `<rework>/meshes/exported/` deduplicated by content hash.
pub fn export_level_meshes(data: &GameData, rework: &Rework, target: &str) -> Result<MeshExportReport, String> {
    let level_names: Vec<String> = if target.eq_ignore_ascii_case("all") {
        data.levels.clone()
    } else {
        let found = data
            .levels
            .iter()
            .find(|n| n.eq_ignore_ascii_case(target))
            .cloned()
            .ok_or_else(|| format!("unknown level {target:?} (try e.g. Wood_10 or all)"))?;
        vec![found]
    };

    let export_root = rework.meshes_dir().join("exported");
    let mut seen_hashes: HashSet<u32> = HashSet::new();
    let mut report = MeshExportReport::default();

    for name in &level_names {
        let level = match Level::load(&data.dir, name) {
            Ok(l) => l,
            Err(e) => {
                report.failed.push(format!("{name}: {e}"));
                continue;
            }
        };
        report.levels += 1;

        // 1. Dynamic characters & props (`objects/`)
        if let Ok(chars) = Characters::read(&level) {
            // Map mesh pointer -> owning character family name for friendly filenames.
            let mut mesh_family: HashMap<Ptr, String> = HashMap::new();
            for ch in &chars.characters {
                let fam = level
                    .scene
                    .nodes
                    .get(ch.node)
                    .and_then(|n| n.character.as_ref())
                    .and_then(|c| c.family.as_deref())
                    .unwrap_or("prop");
                for entry in ch.objects.iter().flatten() {
                    mesh_family.entry(entry.mesh).or_insert_with(|| fam.to_owned());
                }
                for table in ch.object_tables.values() {
                    for entry in table.objects.iter().flatten() {
                        mesh_family.entry(entry.mesh).or_insert_with(|| fam.to_owned());
                    }
                }
            }
            for (&ptr, mesh) in &chars.meshes {
                let total_tris: usize = mesh.parts.iter().map(|p| p.triangles.len()).sum();
                if mesh.look_at != 0 || total_tris < 8 || mesh.vertices.len() < 6 {
                    continue;
                }
                let hash = mesh_content_hash(&level, mesh, &chars.materials);
                if !seen_hashes.insert(hash) {
                    continue;
                }
                let fam = mesh_family.get(&ptr).map(String::as_str).unwrap_or("object");
                let slug = slugify(if !mesh.name.is_empty() { &mesh.name } else { fam }, "object");
                let path = export_root.join("objects").join(format!("{slug}_{hash:08x}.obj"));
                match export_mesh_obj(&level, mesh, &chars.materials, hash, &path, rework) {
                    Ok(true) => report.written += 1,
                    Ok(false) => report.kept += 1,
                    Err(e) => report.failed.push(e),
                }
            }
        }

        // 2. Static level meshes (`static/<level>/`)
        if let Ok(geo) = StaticGeometry::read(&level) {
            let mut instance_counts: HashMap<Ptr, usize> = HashMap::new();
            for inst in &geo.instances {
                *instance_counts.entry(inst.mesh).or_insert(0) += 1;
            }
            for (&ptr, mesh) in &geo.meshes {
                let total_tris: usize = mesh.parts.iter().map(|p| p.triangles.len()).sum();
                if mesh.look_at != 0 || total_tris < 8 || mesh.vertices.len() < 6 {
                    continue;
                }
                let hash = mesh_content_hash(&level, mesh, &geo.materials);
                if !seen_hashes.insert(hash) {
                    continue;
                }
                let folder = if instance_counts.get(&ptr).copied().unwrap_or(0) > 1 {
                    "static_props".to_owned()
                } else {
                    format!("static/{}", name.to_ascii_lowercase())
                };
                let slug = slugify(&mesh.name, "static");
                let path = export_root.join(folder).join(format!("{slug}_{hash:08x}.obj"));
                match export_mesh_obj(&level, mesh, &geo.materials, hash, &path, rework) {
                    Ok(true) => report.written += 1,
                    Ok(false) => report.kept += 1,
                    Err(e) => report.failed.push(e),
                }
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_hash_matches_slug_and_bare_names() {
        assert_eq!(extract_hash_from_filename(Path::new("rayman_a1b2c3d4.obj")), Some(0xa1b2_c3d4));
        assert_eq!(extract_hash_from_filename(Path::new("DEADBEEF.OBJ")), Some(0xdead_beef));
        assert_eq!(extract_hash_from_filename(Path::new("no_hash_here.obj")), None);
    }

    #[test]
    fn obj_parser_triangulates_quads_preserves_parts_and_computes_normals() {
        let dir = std::env::temp_dir().join("remaster_havoc_obj_test");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("crate_0123abcd.obj");
        fs::write(
            &path,
            "\
# test mesh
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
usemtl part_2
f 1/1 2/2 3/3 4/4
",
        )
        .unwrap();
        let parsed = read_obj(&path).expect("OBJ must parse");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(parsed.vertices.len(), 4);
        assert_eq!(parsed.parts.len(), 1);
        assert_eq!(parsed.parts[0].part_index, 2);
        assert_eq!(parsed.parts[0].corners.len(), 6, "quad must fan-triangulate into 2 triangles (6 corners)");
        // Auto-computed normals must point +Z.
        for n in &parsed.normals {
            assert!((n.z - 1.0).abs() < 1e-4, "expected +Z normal, got {n:?}");
        }
        // OBJ V=0 maps to top-down V=1.0; OBJ V=1 maps to top-down V=0.0.
        assert!((parsed.parts[0].corners[0].1[1] - 1.0).abs() < 1e-5);
        assert!((parsed.parts[0].corners[2].1[1] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn skin_weight_transfer_preserves_exact_and_interpolates_midpoints() {
        let orig_v = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let orig_w = vec![vec![(0u8, 1.0f32)], vec![(1u8, 1.0f32)]];
        let new_v = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let transferred = transfer_skin_weights(&orig_v, &orig_w, &new_v);
        assert_eq!(transferred[0], vec![(0, 1.0)]);
        assert_eq!(transferred[2], vec![(1, 1.0)]);
        assert_eq!(transferred[1].len(), 2);
        let sum: f32 = transferred[1].iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "transferred weights must sum to 1.0, got {sum}");
        assert!((transferred[1][0].1 - 0.5).abs() < 1e-3);
    }

    #[test]
    fn mesh_rework_index_skips_exported_subfolder() {
        let dir = std::env::temp_dir().join("remaster_havoc_idx_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("exported/objects")).unwrap();
        fs::create_dir_all(dir.join("objects")).unwrap();
        fs::write(dir.join("exported/objects/crate_11112222.obj"), "v 0 0 0\n").unwrap();
        fs::write(dir.join("objects/crate_33334444.obj"), "v 0 0 0\n").unwrap();

        let idx = MeshReworkIndex::scan(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(idx.len(), 1);
        assert!(idx.by_hash.contains_key(&0x3333_4444));
        assert!(!idx.by_hash.contains_key(&0x1111_2222));
    }
}
