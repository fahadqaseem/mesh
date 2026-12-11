"""Repair a Route A run's connectivity with its vertices fixed (plan of 11 Dec, second part, item B).

For each run (a TS+ model from scripts/tsplus_from_mesh.py, e.g. outputs/routeA2/thingi_105924_patch/gtref_e5nf), its
final vertices V1 keep their positions, colours and opacities; only the faces change (photo2mesh.mesh.connectivity):
  flip  edge flips on the run's own faces (folds first, then the smallest angle), flip_repair_rounds
  bpa   the same vertices triangulated again by ball pivoting (radii 0.5-2.8 x the start mesh's median edge)
Each repaired copy is a TS+ model folder that TS+'s render.py can score as it scores the run itself:
  <out>/<token dir>/<start>_<variant>-<method>/
      point_cloud/iteration_<it>/point_cloud_state_dict.pt   the run's state with _triangle_indices replaced
      cfg_args, cameras.json                                  copied (render.py reads the scene path from cfg_args)
      tsplus_mesh.npz                                         V1, the new faces, colours, opacity (as the run's)
      repair.json                                             method, counts, the source run
Usage (p2m env, CPU, a few seconds per run):
    python scripts/connectivity_repair.py --runs outputs/routeA2/thingi_105924{,_patch}/{tsdf,gtref}_e5nf \
        --out outputs/connectivity_repair
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from photo2mesh.mesh.connectivity import ball_pivot, edge_folds, flip_repair_rounds, pca_axes

METHODS = ("flip", "bpa")


def repair(v1: np.ndarray, f: np.ndarray, edge: float, method: str) -> tuple[np.ndarray, dict]:
    """New faces over the fixed vertices v1 (see the module docstring) and counts."""
    ax = pca_axes(v1)
    t0 = time.time()
    if method == "flip":
        f2, info = flip_repair_rounds(v1, f, ax)
    elif method == "bpa":
        f2, info = ball_pivot(v1, edge)
    else:
        raise ValueError(method)
    info["seconds"] = time.time() - t0
    for tag, faces in (("before", f), ("after", f2)):                # folds against the vertices' own PCA axes
        fo = edge_folds(v1, faces, axis_vertex=ax)
        info[f"pca_fold_edge_share_{tag}"] = fo["fold_edge_share"]
    return f2, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/connectivity_repair")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    args = ap.parse_args()
    import torch
    for r in map(Path, args.runs):
        start = r.name.split("_")[0]
        init = np.load(r.parent / f"init_{start}.npz")
        z = np.load(r / "tsplus_mesh.npz")
        v0, f0 = init["vertices"].astype(np.float64), init["faces"].astype(np.int64)
        v1 = z["vertices"].astype(np.float64)
        assert np.array_equal(f0, z["faces"].astype(np.int64)), f"{r}: faces differ from the start already"
        e = np.unique(np.sort(np.concatenate([f0[:, [0, 1]], f0[:, [1, 2]], f0[:, [2, 0]]]), axis=1), axis=0)
        edge = float(np.median(np.linalg.norm(v0[e[:, 0]] - v0[e[:, 1]], axis=1)))
        its = sorted(r.glob("point_cloud/iteration_*"), key=lambda q: int(q.name.split("_")[-1]))
        state = torch.load(its[-1] / "point_cloud_state_dict.pt", map_location="cpu", weights_only=False)
        for method in args.methods:
            f2, info = repair(v1, f0, edge, method)
            d = Path(args.out) / r.parent.name / f"{r.name}-{method}"
            if d.exists():
                shutil.rmtree(d)
            (d / "point_cloud" / its[-1].name).mkdir(parents=True)
            st = dict(state)
            st["_triangle_indices"] = torch.tensor(f2, dtype=torch.int32)
            st["importance_score"] = torch.zeros(len(f2))
            st["image_size"] = torch.zeros(len(f2))
            torch.save(st, d / "point_cloud" / its[-1].name / "point_cloud_state_dict.pt")
            for name in ("cfg_args", "cameras.json"):
                if (r / name).exists():
                    shutil.copy2(r / name, d / name)
            np.savez(d / "tsplus_mesh.npz", vertices=z["vertices"], faces=f2.astype(np.int32), colors=z["colors"],
                     opacity=z["opacity"])
            rec = {"source_run": str(r), "init": str(r.parent / f"init_{start}.npz"), "method": method,
                   "start_edge_median": edge, "faces_before": int(len(f0)), "faces_after": int(len(f2)), **info}
            (d / "repair.json").write_text(json.dumps(rec, indent=2))
            print(f"[connectivity_repair] {r} -> {d}: {method}, {len(f0)} -> {len(f2)} faces, PCA folds "
                  f"{info['pca_fold_edge_share_before']:.3f} -> {info['pca_fold_edge_share_after']:.3f} "
                  f"({info['seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
