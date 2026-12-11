"""Chamfer of Route A meshes after a Sim(3) ICP alignment to the GT (11 Dec plan, item 2).

Route A's geometry gain from TSDF starts (Chamfer x0.73 for c5, x0.84 for a5 on 10 Dec) could partly be the GT training
cameras pulling a slightly misaligned start mesh (VGGT poses, aligned to the GT frame by one similarity) onto the GT
frame: a global correction, not a better surface. Here every mesh (the start and each run's final mesh) is first moved
by its own best similarity onto the GT surface (trimmed point-to-point ICP with scale, photo2mesh.eval.align.icp_sim3,
from 50,000 surface samples to 100,000 GT samples), then scored by protocol v1 as before. What survives the alignment is
the surface change; the rest was the frame. The similarity's size is reported too (scale, rotation, centroid shift in %
of the object size).

Usage (p2m env, CPU):
    python scripts/icp_chamfer.py --runs outputs/routeA2/thingi_105924/tsdf_c5 outputs/routeA_vggtcam/thingi_105924/tsdf_c5 \
        [--out outputs/icp_chamfer.json]
Each run folder needs tsplus_mesh.npz and eval.json (scene, init); the start mesh is the run's init .npz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from photo2mesh.eval.align import apply_sim3, icp_sim3
from photo2mesh.eval.protocol import score_mesh, unit_cube_transform
from photo2mesh.io import load_mesh

KEYS = ("CD", "F1@0.01", "NC")


def icp_score(v: np.ndarray, f: np.ndarray, gt: trimesh.Trimesh, gt_pts: np.ndarray, scale: float,
              n: int = 50_000) -> dict:
    """Protocol v1 scores of the mesh as it is and after its best similarity onto the GT (trimmed ICP)."""
    m = trimesh.Trimesh(v, f, process=False)
    pts = trimesh.sample.sample_surface(m, n, seed=0)[0]
    (s, R, t), err = icp_sim3(pts, gt_pts, with_scale=True)
    v2 = apply_sim3(v, s, R, t)
    raw, aligned = score_mesh(m, gt), score_mesh(trimesh.Trimesh(v2, f, process=False), gt)
    c = pts.mean(0)
    return {**{f"{k}_raw": raw[k] for k in KEYS}, **{f"{k}_icp": aligned[k] for k in KEYS},
            "icp_scale": float(s),
            "icp_rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
            "icp_shift_pct": float(np.linalg.norm(apply_sim3(c[None], s, R, t)[0] - c) * scale * 100),
            "icp_err_pct": float(err * scale * 100)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/icp_chamfer.json")
    args = ap.parse_args()
    gts: dict[str, tuple] = {}
    starts: dict[str, dict] = {}
    rows = []
    for r in [Path(x) for x in args.runs]:
        if not (r / "tsplus_mesh.npz").exists() or not (r / "eval.json").exists():
            print(f"[icp_chamfer] {r}: no tsplus_mesh.npz / eval.json, skipped")
            continue
        ev = json.loads((r / "eval.json").read_text())
        scene = ev["scene"]
        if scene not in gts:
            gt = load_mesh(Path(scene) / "gt_normalized.ply")
            gts[scene] = (gt, trimesh.sample.sample_surface(gt, 100_000, seed=1)[0], unit_cube_transform(gt)[1])
        gt, gt_pts, scale = gts[scene]
        a, b = np.load(ev["init"]), np.load(r / "tsplus_mesh.npz")
        f = a["faces"].astype(np.int64)
        key = str(Path(ev["init"]).resolve())
        if key not in starts:
            starts[key] = icp_score(a["vertices"].astype(np.float64), f, gt, gt_pts, scale)
        row = {"run": str(r), "init": ev["init"], "scene": scene, "start": starts[key],
               "final": icp_score(b["vertices"].astype(np.float64), f, gt, gt_pts, scale)}
        st, fi = row["start"], row["final"]
        row["CD_ratio_raw"] = fi["CD_raw"] / st["CD_raw"]
        row["CD_ratio_icp"] = fi["CD_icp"] / st["CD_icp"]
        rows.append(row)
        print(f"[icp_chamfer] {r}: Chamfer start {st['CD_raw']:.3f} -> final {fi['CD_raw']:.3f} (x{row['CD_ratio_raw']:.3f});"
              f" after ICP {st['CD_icp']:.3f} -> {fi['CD_icp']:.3f} (x{row['CD_ratio_icp']:.3f}); ICP on the start: "
              f"scale {st['icp_scale']:.4f}, rotation {st['icp_rot_deg']:.2f} deg, shift {st['icp_shift_pct']:.2f}%",
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"[icp_chamfer] {len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
