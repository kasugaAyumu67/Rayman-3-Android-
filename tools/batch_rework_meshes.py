#!/usr/bin/env python3
"""Headless Blender batch geometry remesher for Remaster Havoc (`rework/meshes/`).

Automates high-detail beveling, crease-preserving Catmull-Clark subdivision,
optional texture-driven height displacement, UV-preserving decimation, and
weighted normals across hundreds of exported Rayman 3 `.obj` meshes with zero
manual modeling.

Workflow:
  1. Export meshes from one level or the entire game:
       remaster-havoc --export-meshes Wood_10
       remaster-havoc --export-meshes all

  2. Run this script headlessly through Blender (3.6+ / 4.x):
       blender --background --python tools/batch_rework_meshes.py -- \\
         --in  ~/.local/share/remaster-havoc/rework/meshes/exported/objects \\
         --out ~/.local/share/remaster-havoc/rework/meshes/objects \\
         --textures ~/.local/share/remaster-havoc/rework/textures \\
         --subdiv 1 --bevel 0.024 --displace 0.035 --target-tris 4500

  3. Launch Remaster Havoc in Modern mode: every matching `*_HHHHHHHH.obj`
     under `rework/meshes/` loads automatically across all levels, preserving
     UVs, multi-part materials (`part_N`), and skeletal skinning via K-NN weight
     transfer while keeping Classic 2003 mode and CPA collisions untouched!
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

try:
    import bpy
    import bmesh
except ImportError:
    print(
        "ERROR: Run this script inside Blender:\n"
        "  blender --background --python tools/batch_rework_meshes.py -- --in <dir> --out <dir>",
        file=sys.stderr,
    )
    sys.exit(1)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Batch-upgrade exported Remaster Havoc OBJ meshes in Blender.")
    p.add_argument("--in", dest="in_dir", required=True, help="Directory of exported CPA .obj files")
    p.add_argument("--out", dest="out_dir", required=True, help="Output directory under rework/meshes/")
    p.add_argument("--textures", dest="tex_dir", default=None, help="Optional rework/textures dir for Displace modifier")
    p.add_argument("--crease-angle", type=float, default=58.0, help="Sharp edge crease angle in degrees (default: 58)")
    p.add_argument("--bevel", type=float, default=0.024, help="Bevel width in game units; 0 disables bevel (default: 0.024)")
    p.add_argument("--bevel-segments", type=int, default=2, help="Bevel segments (default: 2)")
    p.add_argument("--subdiv", type=int, default=1, help="Catmull-Clark subdivision levels; 0 disables (default: 1)")
    p.add_argument("--displace", type=float, default=0.0, help="Texture height displacement strength; 0 disables (default: 0.0)")
    p.add_argument("--target-tris", type=int, default=6000, help="Max triangles per mesh after decimate (default: 6000)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing files in --out")
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def parse_part_textures(obj_path: Path):
    """Reads `# part_N texture: <rel_path>` comments emitted by `--export-meshes`."""
    mapping = {}
    rx = re.compile(r"^#\s*part_(\d+)\s+texture:\s*(\S+)")
    try:
        with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = rx.match(line.strip())
                if m:
                    mapping[f"part_{m.group(1)}"] = m.group(2)
    except OSError:
        pass
    return mapping


def find_texture_png(tex_dir: Path, r3_path: str):
    if not tex_dir or not r3_path:
        return None
    candidate = (tex_dir / Path(r3_path)).with_suffix(".png")
    return candidate if candidate.is_file() else None


def import_obj_z_up(path: Path):
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.import_scene.obj(filepath=str(path), axis_forward="Y", axis_up="Z")


def export_obj_z_up(path: Path):
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=str(path),
            forward_axis="Y",
            up_axis="Z",
            export_triangulated_mesh=True,
            export_uv=True,
            export_normals=True,
            export_materials=True,
            export_selected_objects=True,
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=str(path),
            axis_forward="Y",
            axis_up="Z",
            use_triangles=True,
            use_uvs=True,
            use_normals=True,
            use_materials=True,
            use_selection=True,
        )


def process_mesh_file(src: Path, dst: Path, args):
    clear_scene()
    import_obj_z_up(src)
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        return False

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active

    crease_rad = math.radians(args.crease_angle)

    # 1. Weld seam duplicates & mark sharp creases by angle while preserving UVs.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
    crease_layer = bm.edges.layers.float.get("crease_edge")
    if crease_layer is None and hasattr(bm.edges.layers, "crease"):
        crease_layer = bm.edges.layers.crease.verify()
    elif crease_layer is None:
        crease_layer = bm.edges.layers.float.new("crease_edge")

    for e in bm.edges:
        is_sharp = len(e.link_faces) != 2 or e.calc_face_angle(0.0) >= crease_rad
        e.smooth = not is_sharp
        e[crease_layer] = 0.85 if is_sharp else 0.0

    # Smooth shading on faces
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(obj.data)
    bm.free()

    # 2. Automatic angle-limited architectural / mechanical Bevel.
    if args.bevel > 0.0:
        bev = obj.modifiers.new(name="AutoBevel", type="BEVEL")
        bev.limit_method = "ANGLE"
        bev.angle_limit = crease_rad
        bev.width = args.bevel
        bev.segments = max(1, args.bevel_segments)
        bev.clamp_overlap = True
        bev.harden_normals = False

    # 3. Crease-preserving Catmull-Clark Subdivision Surface.
    if args.subdiv > 0:
        sub = obj.modifiers.new(name="AutoSubsurf", type="SUBSURF")
        sub.levels = args.subdiv
        sub.render_levels = args.subdiv
        sub.uv_smooth = "PRESERVE_BOUNDARIES"
        sub.boundary_smooth = "PRESERVE_CORNERS"

    # 4. Optional heightmap Displace driven by the first exported material's PNG.
    if args.displace > 0.0 and args.tex_dir:
        part_tex = parse_part_textures(src)
        first_tex = next(iter(part_tex.values()), None)
        png = find_texture_png(Path(args.tex_dir), first_tex) if first_tex else None
        if png:
            img = bpy.data.images.load(str(png))
            tex = bpy.data.textures.new(name="AutoDispTex", type="IMAGE")
            tex.image = img
            disp = obj.modifiers.new(name="AutoDisplace", type="DISPLACE")
            disp.texture = tex
            disp.texture_coords = "UV"
            disp.strength = args.displace
            disp.mid_level = 0.5

    # Apply geometric modifiers before budget check.
    for mod in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except RuntimeError:
            pass

    # 5. Optional UV-preserving Decimate if polygon count exceeds `--target-tris`.
    tri_count = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
    if args.target_tris > 0 and tri_count > args.target_tris:
        dec = obj.modifiers.new(name="AutoDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.05, args.target_tris / float(tri_count))
        dec.delimit = {"UV", "MATERIAL", "SHARP"}
        try:
            bpy.ops.object.modifier_apply(modifier=dec.name)
        except RuntimeError:
            pass

    # 6. Weighted normals for crisp flat walls + smooth beveled rims.
    wn = obj.modifiers.new(name="AutoWeightedNormal", type="WEIGHTED_NORMAL")
    wn.keep_sharp = True
    try:
        bpy.ops.object.modifier_apply(modifier=wn.name)
    except RuntimeError:
        pass

    dst.parent.mkdir(parents=True, exist_ok=True)
    export_obj_z_up(dst)
    # Remove Blender's generated `.mtl` copy since Remaster Havoc uses CPA materials by `part_N`.
    mtl = dst.with_suffix(".mtl")
    if mtl.exists():
        mtl.unlink()
    return True


def main():
    args = parse_args()
    in_root = Path(args.in_dir).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()

    objs = sorted(in_root.rglob("*.obj"))
    print(f"[batch_rework_meshes] Found {len(objs)} OBJ meshes in {in_root}")
    done, skipped, failed = 0, 0, 0
    for src in objs:
        rel = src.relative_to(in_root)
        dst = out_root / rel
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            if process_mesh_file(src, dst, args):
                done += 1
        except Exception as exc:
            failed += 1
            print(f"  FAILED {rel}: {exc}", file=sys.stderr)
    print(f"[batch_rework_meshes] Done: {done} processed, {skipped} kept, {failed} failed -> {out_root}")


if __name__ == "__main__":
    main()
