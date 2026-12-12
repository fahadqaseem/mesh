"""Export a mesh as OBJ for MeshLab (per-vertex colour as `v x y z r g b`) and write its size, connectivity,
edge-length and aspect-ratio statistics (photo2mesh.eval.mesh_stats.mesh_report).

Inputs:
- `--state`: a Triangle Splatting+ or Mesh Splatting `point_cloud_state_dict.pt` (vertices `triangles_points` [V, 3],
  faces `_triangle_indices` [T, 3], per-vertex SH colours `features_dc` [V, 1, 3]). The colour is the SH DC term only,
  as the authors' create_ply.py writes it (0.2821 * f_dc + 0.5, clamped): view-dependent colour is dropped (Mesh
  Splatting's README: on average 2 dB lower PSNR than the full model).
- `--mesh`: any mesh file trimesh reads (PLY, OBJ, GLB); vertex colours kept if it has them.
- `--cameras`: a 3DGS `cameras.json` of the run (camera centres; fx in pixels at the width it records, which is the
  COLMAP width, not the training width), for the scene-radius and pixel-footprint statistics. `--train-width` (e.g.
  1297 for Mip-NeRF 360 images_4) rescales fx to the training images.
Only vertices some face uses are written; the statistics count both.

    python scripts/mesh_export.py --state <model>/point_cloud/iteration_30000/point_cloud_state_dict.pt \
        --cameras <model>/cameras.json --out outputs/meshlab/<name>.obj --json <model>/mesh_stats.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from photo2mesh.eval.mesh_stats import mesh_report

SH_C0 = 0.28209479177387814


def load_state(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False)
    v = sd["triangles_points"].detach().float().numpy()
    f = sd["_triangle_indices"].detach().long().numpy()
    rgb = None
    dc = sd.get("features_dc")
    if dc is not None and dc.shape[0] == len(v):
        rgb = np.clip(SH_C0 * dc.detach().float().reshape(len(v), 3).numpy() + 0.5, 0.0, 1.0)
    return v, f, rgb


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    import trimesh

    m = trimesh.load(path, process=False, force="mesh")
    rgb = None
    if getattr(m.visual, "kind", None) == "vertex":
        rgb = np.asarray(m.visual.vertex_colors)[:, :3] / 255.0
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), rgb


def write_obj(path: Path, v: np.ndarray, f: np.ndarray, rgb: np.ndarray | None, comment: str) -> None:
    """OBJ with only the used vertices (re-indexed), 1-based faces, colour in [0, 1] after the position."""
    used, inv = np.unique(f, return_inverse=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"# {comment}\n# {len(used)} vertices, {len(f)} faces\n")
        if rgb is not None:
            np.savetxt(fh, np.hstack([v[used], rgb[used]]), fmt="v %.6f %.6f %.6f %.4f %.4f %.4f")
        else:
            np.savetxt(fh, v[used], fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, inv.reshape(f.shape) + 1, fmt="f %d %d %d")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--state", type=Path)
    src.add_argument("--mesh", type=Path)
    ap.add_argument("--cameras", type=Path, default=None)
    ap.add_argument("--train-width", type=float, default=None, help="training image width: fx is rescaled from "
                    "the width cameras.json records")
    ap.add_argument("--out", type=Path, required=True, help="OBJ path (outputs/meshlab/...)")
    ap.add_argument("--json", type=Path, default=None, help="statistics JSON (default: next to the OBJ)")
    args = ap.parse_args()

    v, f, rgb = load_state(args.state) if args.state else load_mesh(args.mesh)
    cams = focal = None
    if args.cameras:
        cj = json.loads(args.cameras.read_text())
        cams = np.array([c["position"] for c in cj], np.float64)
        focal = float(np.median([c["fx"] for c in cj]))
        if args.train_width:
            focal *= args.train_width / float(np.median([c["width"] for c in cj]))
    rep = mesh_report(v, f, cam_centres=cams, focal_px=focal)
    rep["source"] = str(args.state or args.mesh)
    rep["train_width"] = args.train_width
    rep["obj"] = str(args.out)
    rep["colour"] = "SH DC per vertex (as create_ply.py)" if (args.state and rgb is not None) else (
        "vertex colours of the file" if rgb is not None else "none")
    rep["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    write_obj(args.out, v, f, rgb, f"exported by scripts/mesh_export.py from {rep['source']}")
    rep["obj_bytes"] = args.out.stat().st_size
    out_json = args.json or args.out.with_suffix(".json")
    out_json.write_text(json.dumps(rep, indent=2))
    keys = ("V_used", "F", "V_over_F", "boundary_edge_share", "nonmanifold_edges", "components")
    print(json.dumps({k: rep[k] for k in keys}, indent=None))
    print("edge length / median:", {k: round(x, 3) for k, x in rep["edge_length_over_median"].items()})
    print("aspect ratio:", {k: round(x, 3) for k, x in rep["aspect_ratio"].items()})
    print("wrote", args.out, f"({rep['obj_bytes'] / 2**20:.0f} MiB) and", out_json)


if __name__ == "__main__":
    main()
