"""Summarise a Triangle Splatting(+) garden run: PSNR/SSIM/LPIPS, time, GPU memory, vertex/triangle counts, renders.

Usage (inside the variant's env, from slurm/ts_garden.sbatch):
    python scripts/ts_stats.py --variant tsplus --model outputs/ts_garden/tsplus_<job> --train-s 1234 --render-s 56 \
        --gpu-mem outputs/ts_garden/tsplus_<job>/gpu_mem_mib.txt --job <job>
Writes <model>/stats.json and <model>/renders_strip.png (3 test views: ground truth above, render below).

Counts:
- TS+ stores an indexed mesh ("triangles_points" = vertices [V, 3], "_triangle_indices" [T, 3]).
  Triangles per vertex = 3T / (number of vertices that some triangle uses).
- TS stores a triangle soup ("triangles_points" [T, 3, 3]): 3T vertices, each in exactly one triangle. The count of
  distinct vertex positions is also given, as a check that nothing is shared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def counts(state: dict) -> dict:
    """Vertex and triangle counts of a saved point_cloud_state_dict."""
    pts = state["triangles_points"].detach().float().cpu()
    if "_triangle_indices" in state:                                     # TS+: indexed mesh
        tri = state["_triangle_indices"].long().cpu()
        used = torch.unique(tri).numel()
        return {"kind": "indexed mesh", "V_stored": int(pts.shape[0]), "V_used": int(used), "T": int(tri.shape[0]),
                "tri_per_vertex": 3 * tri.shape[0] / max(used, 1)}
    t = pts.shape[0]                                                       # TS: soup
    distinct = np.unique(np.round(pts.reshape(-1, 3).numpy(), 6), axis=0).shape[0]
    return {"kind": "triangle soup", "V_stored": int(3 * t), "V_used": int(3 * t), "V_distinct_positions": int(distinct),
            "T": int(t), "tri_per_vertex": 3 * t / max(distinct, 1)}


def strip(model: Path, out: Path, n: int = 3, width: int = 480) -> list[str]:
    """Ground truth (top) vs render (bottom) for n evenly spaced test views."""
    rdir = model / "test" / "ours_30000"
    names = sorted(p.name for p in (rdir / "renders").glob("*.png"))
    pick = [names[i] for i in np.linspace(0, len(names) - 1, n).astype(int)]
    cols = []
    for nm in pick:
        g, r = Image.open(rdir / "gt" / nm).convert("RGB"), Image.open(rdir / "renders" / nm).convert("RGB")
        h = round(g.height * width / g.width)
        g, r = g.resize((width, h)), r.resize((width, h))
        c = Image.new("RGB", (width, 2 * h)); c.paste(g, (0, 0)); c.paste(r, (0, h)); cols.append(c)
    s = Image.new("RGB", (width * n, cols[0].height), "white")
    for i, c in enumerate(cols):
        s.paste(c, (i * width, 0))
    s.save(out)
    return pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-s", type=float, required=True)
    ap.add_argument("--render-s", type=float, required=True)
    ap.add_argument("--gpu-mem", required=True)
    ap.add_argument("--job", default=None)
    args = ap.parse_args()
    model = Path(args.model)
    state = torch.load(model / "point_cloud" / "iteration_30000" / "point_cloud_state_dict.pt", map_location="cpu",
                       weights_only=False)
    res = json.loads((model / "results.json").read_text())
    mem = [int(x) for x in Path(args.gpu_mem).read_text().split() if x.strip().isdigit()]
    rep = {"variant": args.variant, "job": args.job, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "metrics": res, "train_s": args.train_s, "render_test_s": args.render_s,
           "peak_gpu_mem_gib": max(mem) / 1024 if mem else None, **counts(state)}
    rep["strip_views"] = strip(model, model / "renders_strip.png")
    (model / "stats.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
