"""How well do the Metric3D normal maps that supervise TS+ agree with the true normals, in TS+'s own convention?

TS+ (train.py:158-162) compares its rendered normal with the Metric3D map pixel by pixel, loss 1 - <n_render, n_metric3d>.
The rendered normal (triangle_renderer/__init__.py:126-131, the world-space transform is commented out) is in the
COLMAP camera frame (x right, y down, z forward) and flipped per triangle to face the camera (cuda_rasterizer/forward.cu
:218-258). The Metric3D map is used as Metric3D outputs it (dataset_readers.py:137-140, 178-192). This script renders the
GT mesh's face normals in exactly that convention for every training view and compares them with the stored maps:
mean cosine, the TS+ loss value, angle percentiles, and the same for the 8 axis sign flips of the Metric3D map, which
shows whether the two use the same convention.

Usage (p2m env, CPU): python scripts/tsplus_normal_check.py --root outputs/tsplus_routeA --shapes "105924 697228 77949"
Writes <root>/thingi_<id>/normal_check.json and prints one line per shape.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from photo2mesh.viz import rasterize


def ts_view_normals(v: np.ndarray, f: np.ndarray, c2w_gl: np.ndarray, size: int, yfov_deg: float) -> np.ndarray:
    """(H, W, 3) GT face normals as TS+ renders them (COLMAP camera frame, facing the camera); NaN where empty."""
    _, fid, _ = rasterize(v, f, c2w_gl, size, yfov_deg)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    r = c2w_gl[:3, :3] @ np.diag([1.0, -1.0, -1.0])                     # camera-to-world rotation, COLMAP axes
    nv = n @ r                                                           # = (R^T n) row-wise
    pv = (tri.mean(1) - c2w_gl[:3, 3]) @ r                               # triangle centre in the camera frame
    nv[(nv * pv).sum(1) > 0] *= -1                                       # face the camera, as forward.cu:253-258
    out = np.full((size, size, 3), np.nan)
    hit = fid >= 0
    out[hit] = nv[fid[hit]]
    return out


def compare(nm: np.ndarray, ng: np.ndarray) -> dict:
    """Cosine statistics of the Metric3D normals nm against the GT normals ng on pixels where both exist."""
    ok = np.isfinite(ng).all(-1) & (np.linalg.norm(nm, axis=-1) > 0.1)
    a, b = nm[ok], ng[ok]
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return {"pixels": int(ok.sum()), "cos_mean": float(cos.mean()), "ts_loss": float((1 - cos).mean()),
            "angle_p50": float(np.median(ang)), "angle_p90": float(np.percentile(ang, 90)),
            "share_under_30deg": float((ang < 30).mean())}


def check_shape(d: Path, scene_gt: Path) -> dict:
    """Per-view and pooled comparison for one Route A shape folder."""
    tr = json.loads((d / "scene" / "transforms_train.json").read_text())
    yfov = float(np.degrees(tr["camera_angle_x"]))                      # square images: yfov = xfov
    gt = trimesh.load(scene_gt, force="mesh", process=False)
    v, f = np.asarray(gt.vertices, np.float64), np.asarray(gt.faces, np.int64)
    nms, ngs, per_view = [], [], {}
    for fr in tr["frames"]:
        name = Path(fr["file_path"]).name
        nm = np.asarray(Image.open(d / "scene" / "normals" / f"{name}.png").convert("RGB"), np.float64) / 255.0 * 2 - 1
        ng = ts_view_normals(v, f, np.asarray(fr["transform_matrix"], np.float64), nm.shape[0], yfov)
        per_view[name] = compare(nm, ng)
        nms.append(nm), ngs.append(ng)
    nm, ng = np.stack(nms), np.stack(ngs)
    flips = {"".join("+" if s > 0 else "-" for s in sgn): compare(nm * np.array(sgn), ng)["cos_mean"]
             for sgn in itertools.product([1, -1], repeat=3)}
    return {"as_used": compare(nm, ng), "sign_flips_cos_mean": flips,
            "best_flip": max(flips, key=flips.get), "per_view": per_view}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/tsplus_routeA")
    ap.add_argument("--shapes", default="105924 697228 77949")
    ap.add_argument("--scenes", default="data/scenes_low")
    args = ap.parse_args()
    for s in args.shapes.split():
        d = Path(args.root) / f"thingi_{s}"
        r = check_shape(d, Path(args.scenes) / f"thingi_{s}" / "gt_normalized.ply")
        (d / "normal_check.json").write_text(json.dumps(r, indent=1))
        a = r["as_used"]
        print(f"[normal_check] thingi_{s}: as used cos {a['cos_mean']:.3f} (TS+ loss {a['ts_loss']:.3f}), angle p50 "
              f"{a['angle_p50']:.1f} p90 {a['angle_p90']:.1f} deg, <30 deg {a['share_under_30deg']:.2f}; best sign "
              f"flip {r['best_flip']} cos {r['sign_flips_cos_mean'][r['best_flip']]:.3f}; all flips "
              + " ".join(f"{k}:{v:.2f}" for k, v in r["sign_flips_cos_mean"].items()))


if __name__ == "__main__":
    main()
