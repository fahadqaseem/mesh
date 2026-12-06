"""How much protocol v1's Chamfer moves with the 5,000-point pick alone (explains small Grid vs Mac differences).

Usage: python scripts/cd_subsample_spread.py [--seeds 20] [--out outputs/cd_subsample_spread.json]
For each set B shape and cloud (Grid <s>_grid8 / <s>_grid12r3, Mac outputs/mac_ref/<s>_dense / <s>_v12r3): the
protocol's Chamfer (score_points: 5,000 random cloud points vs the fixed 5,000 GT samples, seed 1) recomputed for
seeds 0..n-1 of the cloud pick (seed 0 = the reported number); plus the noise floor of the cloud-to-cloud distance
in grid_compare.py (two disjoint 200k picks of the same Grid cloud).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from photo2mesh.eval.metrics import sample_surface
from photo2mesh.eval.protocol import N_CD, chamfer_hausdorff, unit_cube_transform
from photo2mesh.io import load_mesh, load_points_ply

SHAPES = [f"thingi_{i}" for i in Path("configs/step5_shapes.txt").read_text().split()]
PAIRS = {"8": ("_grid8", "_dense"), "12r3": ("_grid12r3", "_v12r3")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="outputs/cd_subsample_spread.json")
    args = ap.parse_args()
    res = {}
    for s in SHAPES:
        import trimesh
        gt = load_mesh(Path("data/scenes") / s / "gt_normalized.ply")
        c, k = unit_cube_transform(gt)
        g = sample_surface(trimesh.Trimesh((gt.vertices - c) * k, gt.faces, process=False), N_CD, seed=1)[0]
        for rig, (gs, ms) in PAIRS.items():
            row = {}
            for who, run in (("grid", Path("outputs") / f"{s}{gs}"), ("mac", Path("outputs/mac_ref") / f"{s}{ms}")):
                p = (load_points_ply(run / "align" / "points_aligned.ply")["points"].astype(np.float64) - c) * k
                cds = [100 * chamfer_hausdorff(p[np.random.default_rng(i).choice(len(p), N_CD, replace=False)], g)[0]
                       for i in range(args.seeds)]
                row[who] = {"cd_seed0": cds[0], "cd_mean": float(np.mean(cds)), "cd_std": float(np.std(cds, ddof=1)),
                            "cd_min": float(np.min(cds)), "cd_max": float(np.max(cds))}
                if who == "grid":
                    idx = np.random.default_rng(99).permutation(len(p))
                    a, b = p[idx[:200_000]], p[idx[200_000:400_000]]
                    row["cloud_floor"] = float(100 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()))
            res[f"{s}|{rig}"] = row
            print(s, rig, {w: round(row[w]["cd_std"], 3) for w in ("grid", "mac")},
                  "means", round(row["grid"]["cd_mean"], 2), round(row["mac"]["cd_mean"], 2), "floor", round(row["cloud_floor"], 2))
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
