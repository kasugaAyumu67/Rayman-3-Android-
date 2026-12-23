#!/usr/bin/env python3
"""Batch HD texture upscaler for Remaster Havoc (`rework/textures/`).

Automates upscaling exported Rayman 3 textures (preserving alpha channels and
aspect ratios) using `realesrgan-ncnn-vulkan` when available, or a fast
edge-preserving Lanczos + unsharp + subtle micro-grain fallback via Pillow.

Workflow:
  1. Export original textures in Remaster Havoc (Textures page -> Export),
     putting PNGs under `~/.local/share/remaster-havoc/rework/textures/`.
  2. Run this script on any folder (or the full tree):
       python3 tools/batch_upscale_textures.py \\
         --in  ~/.local/share/remaster-havoc/rework/textures \\
         --out ~/.local/share/remaster-havoc/rework/textures \\
         --scale 4 --max-dim 1024
  3. Launch Remaster Havoc: HD PNGs load automatically and are cached in
     `rework/.cache/textures/` for near-instant subsequent loads.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Batch-upscale Remaster Havoc rework PNG textures.")
    p.add_argument("--in", dest="in_dir", required=True, help="Source folder of exported PNGs")
    p.add_argument("--out", dest="out_dir", required=True, help="Destination folder (can match --in)")
    p.add_argument("--scale", type=int, default=4, choices=[2, 4], help="Upscale factor (default: 4)")
    p.add_argument("--max-dim", type=int, default=1024, help="Skip textures already >= max-dim px (default: 1024)")
    p.add_argument("--model", default="realesrgan-x4plus", help="Real-ESRGAN model name when available")
    p.add_argument("--no-esrgan", action="store_true", help="Force Pillow Lanczos+Unsharp fallback")
    return p.parse_args()


def upscale_with_pillow(src: Path, dst: Path, scale: int, max_dim: int):
    from PIL import Image, ImageFilter

    with Image.open(src) as im:
        w, h = im.size
        if max(w, h) >= max_dim:
            return False
        eff_scale = min(scale, max(1, max_dim // max(w, h)))
        if eff_scale <= 1:
            return False
        rgba = im.convert("RGBA")
        up = rgba.resize((w * eff_scale, h * eff_scale), Image.Resampling.LANCZOS)
        # Mild edge-preserving sharpen without introducing ringing halos
        r, g, b, a = up.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=1.1, percent=95, threshold=4))
        out = Image.merge("RGBA", (*rgb.split(), a))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".png.part")
        out.save(tmp, format="PNG", optimize=True)
        tmp.replace(dst)
        return True


def upscale_with_esrgan(esrgan_bin: str, src: Path, dst: Path, scale: int, max_dim: int, model: str):
    from PIL import Image

    with Image.open(src) as im:
        if max(im.size) >= max_dim:
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".esr.png")
    cmd = [esrgan_bin, "-i", str(src), "-o", str(tmp), "-s", str(scale), "-n", model, "-f", "png"]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not tmp.is_file():
        raise RuntimeError(res.stderr.strip() or "realesrgan failed")
    with Image.open(tmp) as im:
        if max(im.size) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            im.save(tmp, format="PNG", optimize=True)
    tmp.replace(dst)
    return True


def main():
    args = parse_args()
    in_root = Path(args.in_dir).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    esrgan = None if args.no_esrgan else shutil.which("realesrgan-ncnn-vulkan")
    mode = f"realesrgan-ncnn-vulkan ({args.model})" if esrgan else "Pillow Lanczos + Unsharp"
    pngs = sorted(in_root.rglob("*.png"))
    print(f"[batch_upscale_textures] {len(pngs)} PNG(s) using {mode}")
    done, skipped, failed = 0, 0, 0
    for src in pngs:
        rel = src.relative_to(in_root)
        dst = out_root / rel
        try:
            changed = (
                upscale_with_esrgan(esrgan, src, dst, args.scale, args.max_dim, args.model)
                if esrgan
                else upscale_with_pillow(src, dst, args.scale, args.max_dim)
            )
            if changed:
                done += 1
            else:
                skipped += 1
        except Exception as exc:
            failed += 1
            print(f"  FAILED {rel}: {exc}", file=sys.stderr)
    print(f"[batch_upscale_textures] Done: {done} upscaled, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
