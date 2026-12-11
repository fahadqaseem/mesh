"""Score one Route A run: the MeshFlow start mesh vs the TS+ result (same faces), against the true mesh and the photos.

Usage (p2m env, CPU, a few seconds):
    python scripts/tsplus_mesh_eval.py --run outputs/tsplus_routeA/<s>/<input>_<E> --init <start .npz> --scene data/scenes_low/<s>
Reads <run>/tsplus_mesh.npz and tsplus_run.json (scripts/tsplus_from_mesh.py), results.json and per_view.json (TS+'s
metrics.py on the held-out views), train.log (held-out PSNR every 1000 iterations), gpu_mem_mib.txt, wall_s.txt.
Writes <run>/eval.json:
- appearance: held-out PSNR / SSIM / LPIPS (TS+'s own render.py + metrics.py), PSNR curve;
- geometry, before and after: protocol v1 score_mesh (Chamfer, HD, NC, F1@0.01/0.02; protocol frame = GT bbox centre,
  largest GT extent 1), exact vertex-to-GT distance (Open3D);
- change: vertex displacement (x100 protocol frame: mean, p50, p95, max), split into the part along the GT normal and
  the part along the GT surface; flipped faces (normal reversed against the start);
- shape: triangle aspect ratio R / (2r) histogram before / after, HD-PEA's G; valence histogram (fixed topology:
  identical, checked); connectivity before / after (checked identical);
- where vertices move: toward GT creases (GT edges with dihedral > 30 deg) and toward colour change (the analytic
  procedural texture of scripts/render_views.py, seed 0: the colour each render shows); with --texture patches
  (hard-edged patches, render_views.py --texture patches) instead: do mesh edges move onto the colour boundaries
  (the Voronoi bisectors on the GT surface where the patch colour changes)?
- run: train time, peak GPU memory, triangles TS+'s final clean-up would have deleted.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from photo2mesh.eval.mesh_stats import (AR_BINS, aspect_ratio, connectivity, flipped_faces, histogram, valence)
from photo2mesh.eval.protocol import score_mesh, unit_cube_transform
from photo2mesh.io import load_mesh

sys.path.insert(0, str(Path(__file__).parent))
from render_views import patch_cells, patch_colours, patch_seeds  # noqa: E402  (pyrender is not imported)

CREASE_DEG = 30.0          # GT edges sharper than this are "sharp geometry changes"
NEAR_CREASE = 0.02         # vertices this close to a crease (protocol units = 2% of the object) are tested
MOVED = 0.001              # vertices that moved more than 0.1% of the object count as moved
KEYS = ["CD", "HD", "NC", "F1@0.01", "F1@0.02", "P@0.01", "R@0.01", "G", "watertight", "V", "F"]


def closest_on_gt(gt: trimesh.Trimesh, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest points on the GT surface, their face normals, and distances (Open3D RaycastingScene)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(gt.vertices, np.float32)), o3d.core.Tensor(np.asarray(gt.faces, np.uint32)))
    q = scene.compute_closest_points(o3d.core.Tensor(np.asarray(pts, np.float32)))
    cp = q["points"].numpy().astype(np.float64)
    n = gt.face_normals[q["primitive_ids"].numpy().astype(np.int64)]
    return cp, n, np.linalg.norm(cp - pts, axis=1)


def crease_points(gt: trimesh.Trimesh, step: float) -> np.ndarray:
    """Points every `step` along the GT edges whose dihedral angle exceeds CREASE_DEG."""
    g = trimesh.Trimesh(gt.vertices, gt.faces, process=True)
    e = g.face_adjacency_edges[g.face_adjacency_angles > np.deg2rad(CREASE_DEG)]
    if len(e) == 0:
        return np.zeros((0, 3))
    a, b = g.vertices[e[:, 0]], g.vertices[e[:, 1]]
    out = []
    for i in range(len(e)):
        n = max(2, int(np.ceil(np.linalg.norm(b[i] - a[i]) / step)) + 1)
        t = np.linspace(0, 1, n)[:, None]
        out.append(a[i] * (1 - t) + b[i] * t)
    return np.concatenate(out)


class ProceduralTexture:
    """The texture of our renders (scripts/render_views.py procedural_colours + textured_copy, seed 0, 6 waves):
    per channel a sum of 3D sines, min-max normalised over the vertices of the GT subdivided to 0.015 edges, mapped
    to 40..240. grad(p) gives the 3D colour gradient (3 channels x 3 axes, 0-255 units per unit length)."""

    def __init__(self, gt: trimesh.Trimesh, seed: int = 0, n_waves: int = 6, max_edge: float = 0.015):
        rng = np.random.default_rng(seed)
        self.waves = []
        for _ in range(3):
            ch = []
            for _ in range(n_waves):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                freq = rng.uniform(2.0, 10.0)
                ch.append((d, freq, rng.uniform(0, 2 * np.pi)))
            self.waves.append(ch)
        v, _ = trimesh.remesh.subdivide_to_size(gt.vertices, gt.faces, max_edge=max_edge, max_iter=20)
        s = self.raw(v)
        self.lo, self.ptp = s.min(0), np.ptp(s, axis=0) + 1e-9

    def raw(self, p: np.ndarray) -> np.ndarray:
        return np.stack([sum(np.sin(2 * np.pi * f * p @ d + ph) for d, f, ph in ch) for ch in self.waves], axis=1)

    def grad(self, p: np.ndarray) -> np.ndarray:
        g = [sum(2 * np.pi * f * np.cos(2 * np.pi * f * p @ d + ph)[:, None] * d[None] for d, f, ph in ch)
             for ch in self.waves]
        return np.stack(g, axis=1) * (200.0 / self.ptp)[None, :, None]


def tangent_grad_norm(tex: ProceduralTexture, p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """|colour gradient along the surface| at points p with surface normals n (0-255 per protocol unit... x scale)."""
    g = tex.grad(p)                                                   # (N, 3 channels, 3 axes)
    g_t = g - (g @ n[:, :, None]) * n[:, None, :]
    return np.linalg.norm(g_t.reshape(len(p), -1), axis=1)


def where_moved(gt: trimesh.Trimesh, v0: np.ndarray, v1: np.ndarray, scale: float, texture: str = "procedural") -> dict:
    """Do vertices move toward sharp geometry (GT creases) or toward colour change (procedural texture)?"""
    cp0, n0, _ = closest_on_gt(gt, v0)
    d = v1 - v0
    dn = (d * n0).sum(1)
    dt = d - dn[:, None] * n0
    out = {"disp_normal_mean": float(np.abs(dn).mean() * scale * 100),
           "disp_tangent_mean": float(np.linalg.norm(dt, axis=1).mean() * scale * 100)}
    moved = np.linalg.norm(d, axis=1) * scale > MOVED
    out["moved_share"] = float(moved.mean())
    cr = crease_points(gt, step=0.002 / scale)
    if len(cr):
        tree = cKDTree(cr)
        d0, i0 = tree.query(v0)
        d1, _ = tree.query(v1)
        near = d0 * scale < NEAR_CREASE
        to_crease = cr[i0] - v0
        cosc = (dt * to_crease).sum(1) / np.maximum(np.linalg.norm(dt, axis=1) * np.linalg.norm(to_crease, axis=1), 1e-12)
        sel = near & moved
        out.update({"crease_vertices": int(near.sum()),
                    "crease_dist_before": float(d0[near].mean() * scale * 100) if near.any() else None,
                    "crease_dist_after": float(d1[near].mean() * scale * 100) if near.any() else None,
                    "crease_closer_share": float((d1[sel] < d0[sel]).mean()) if sel.any() else None,
                    "crease_cos_tangent_mean": float(cosc[sel].mean()) if sel.any() else None,
                    "spearman_tangent_vs_crease_proximity": float(spearmanr(np.linalg.norm(dt, axis=1), -d0)[0])})
    if texture != "procedural":
        return out
    tex = ProceduralTexture(gt)
    gmag = tangent_grad_norm(tex, cp0, n0)
    h = 0.002 / scale                                                  # direction of increasing colour contrast
    gdir = np.zeros_like(cp0)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        gdir[:, k] = (tangent_grad_norm(tex, cp0 + e, n0) - tangent_grad_norm(tex, cp0 - e, n0)) / (2 * h)
    gdir -= (gdir * n0).sum(1)[:, None] * n0
    cosg = (dt * gdir).sum(1) / np.maximum(np.linalg.norm(dt, axis=1) * np.linalg.norm(gdir, axis=1), 1e-12)
    hi = gmag > np.quantile(gmag, 0.9)
    out.update({"colour_grad_mean": float(gmag.mean() / scale), "colour_cos_tangent_mean": float(cosg[moved].mean())
                if moved.any() else None,
                "spearman_tangent_vs_colour_grad": float(spearmanr(np.linalg.norm(dt, axis=1), gmag)[0]),
                "disp_top10pct_colour_grad": float(np.linalg.norm(d[hi], axis=1).mean() * scale * 100),
                "disp_other_vertices": float(np.linalg.norm(d[~hi], axis=1).mean() * scale * 100)})
    return out


NEAR_BOUNDARY = 0.005     # edge samples this close to a colour boundary (protocol units) count as on it


def patch_boundary(gt: trimesh.Trimesh, seed: int = 0, n_cells: int = 24, n: int = 1_500_000, k: int = 8) -> np.ndarray:
    """Points on the GT surface where the patch colour changes: n area-weighted surface samples, and every pair of
    neighbours (k nearest) with different colours cut where the segment between them crosses the bisector plane of
    the two cells' seeds. (Subdividing CAD meshes to a fixed edge length explodes on their long sliver triangles.)"""
    p = trimesh.sample.sample_surface(gt, n, seed=seed)[0]
    cell = patch_cells(p, seed, n_cells)
    col = patch_colours(cell)
    _, nb = cKDTree(p).query(p, k=k + 1)
    i = np.repeat(np.arange(len(p)), k)
    j = nb[:, 1:].ravel()
    keep = (i < j) & (col[i] != col[j]).any(1)
    i, j = i[keep], j[keep]
    a, b = p[i], p[j]
    seeds = patch_seeds(seed, n_cells)
    sa, sb = seeds[cell[i]], seeds[cell[j]]
    den = 2 * ((b - a) * (sb - sa)).sum(1)
    t = ((sb ** 2).sum(1) - (sa ** 2).sum(1) - 2 * (a * (sb - sa)).sum(1)) / np.where(np.abs(den) > 1e-12, den, 1e-12)
    return a + np.clip(t, 0, 1)[:, None] * (b - a)


def edge_samples(v: np.ndarray, f: np.ndarray, step: float, return_edges: bool = False) -> tuple[np.ndarray, ...]:
    """Points every `step` along the unique edges of a mesh, and the edge length each point stands for.

    With return_edges, also the unique edges (E, 2; sorted vertex pairs in lexicographic order) and each point's edge.
    """
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    a, b = v[e[:, 0]], v[e[:, 1]]
    ln = np.linalg.norm(b - a, axis=1)
    n = np.maximum(1, np.ceil(ln / step).astype(int))
    idx = np.repeat(np.arange(len(e)), n)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    t = ((k + 0.5) / n[idx])[:, None]
    pts, w = a[idx] * (1 - t) + b[idx] * t, (ln / n)[idx]
    return (pts, w, e, idx) if return_edges else (pts, w)


def colour_boundary(gt: trimesh.Trimesh, v0: np.ndarray, v1: np.ndarray, f: np.ndarray, scale: float,
                    n_cells: int = 24, f1: np.ndarray | None = None) -> dict:
    """Do mesh edges move onto the colour boundaries of the patches texture? Before (start mesh) and after (faces f1
    after training if they changed: --flip_every)."""
    bp = patch_boundary(gt, n_cells=n_cells)
    tb = cKDTree(bp)
    out = {"boundary_points": int(len(bp))}
    for tag, v, ff in (("before", v0, f), ("after", v1, f if f1 is None else f1)):
        es, w = edge_samples(v, ff, 0.002 / scale)
        d_edge, _ = cKDTree(es).query(bp)                       # boundary -> nearest mesh edge
        d_bnd, _ = tb.query(es)                                 # mesh edge -> nearest boundary
        out[f"boundary_to_edge_mean_{tag}"] = float(d_edge.mean() * scale * 100)
        out[f"boundary_to_edge_p50_{tag}"] = float(np.median(d_edge) * scale * 100)
        out[f"edge_length_on_boundary_{tag}"] = float(w[d_bnd * scale < NEAR_BOUNDARY].sum() / w.sum())
    d0, _ = tb.query(v0)
    d1, _ = tb.query(v1)
    near = d0 * scale < NEAR_CREASE
    moved = np.linalg.norm(v1 - v0, axis=1) * scale > MOVED
    sel = near & moved
    out.update({"boundary_vertices": int(near.sum()),
                "boundary_vertex_dist_before": float(d0[near].mean() * scale * 100) if near.any() else None,
                "boundary_vertex_dist_after": float(d1[near].mean() * scale * 100) if near.any() else None,
                "boundary_closer_share": float((d1[sel] < d0[sel]).mean()) if sel.any() else None})
    return out


def geometry_curve(run: Path, f: np.ndarray, gt: trimesh.Trimesh) -> list[dict] | None:
    """Protocol v1 (Chamfer, F1@0.01, NC) of the mesh at every curve point: <run>/curve_vertices.npz, written by
    scripts/tsplus_from_mesh.py every --curve_every iterations (iteration 0 = the start mesh)."""
    p = run / "curve_vertices.npz"
    if not p.exists():
        return None
    z = np.load(p)
    rows = []
    for it, v in zip(z["iterations"], z["vertices"]):
        sc = score_mesh(trimesh.Trimesh(v.astype(np.float64), f, process=False), gt)
        rows.append({"iteration": int(it), "CD": float(sc["CD"]), "F1@0.01": float(sc["F1@0.01"]), "NC": float(sc["NC"])})
    return rows


def psnr_curve(log: Path) -> dict[int, float]:
    pat = re.compile(r"\[ITER (\d+)\] Evaluating test: L1 (?:tensor\()?[\d.e+-]+.*?PSNR (?:tensor\()?([\d.]+)")
    return {int(m.group(1)): float(m.group(2)) for m in pat.finditer(log.read_text())} if log.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--texture", choices=["procedural", "patches", "original"], default="procedural",
                    help="texture of the photos: picks the colour-change test")
    ap.add_argument("--patch-cells", type=int, default=24)
    args = ap.parse_args()
    run = Path(args.run)
    a, b = np.load(args.init), np.load(run / "tsplus_mesh.npz")
    v0, f = a["vertices"].astype(np.float64), a["faces"].astype(np.int64)
    v1, f1 = b["vertices"].astype(np.float64), b["faces"].astype(np.int64)
    tr = json.loads((run / "tsplus_run.json").read_text())
    same = np.array_equal(f, f1)                     # --flip_every (tsplus_from_mesh.py): V fixed, faces flipped
    assert same or tr.get("flip_every"), "faces changed: the topology was not fixed"
    gt = load_mesh(Path(args.scene) / "gt_normalized.ply")
    centre, scale = unit_cube_transform(gt)
    m0, m1 = trimesh.Trimesh(v0, f, process=False), trimesh.Trimesh(v1, f1, process=False)
    s0, s1 = score_mesh(m0, gt), score_mesh(m1, gt)
    c0, c1 = connectivity(v0, f), connectivity(v1, f1)
    assert c0 == c1                                  # flips keep V, T and the edge, boundary and non-manifold counts
    disp = np.linalg.norm(v1 - v0, axis=1) * scale * 100
    ar0, ar1 = aspect_ratio(v0, f), aspect_ratio(v1, f1)
    flip = flipped_faces(v0, v1, f) if same else None   # against the start: defined only for the start's faces
    val = valence(f, len(v0))
    val = val[val > 0]
    _, _, dist0 = closest_on_gt(gt, v0)
    _, _, dist1 = closest_on_gt(gt, v1)
    res = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else {}
    app = next(iter(res.values()), {})
    mem = np.loadtxt(run / "gpu_mem_mib.txt", ndmin=1) if (run / "gpu_mem_mib.txt").exists() else np.zeros(0)
    mem = mem if mem.size else np.zeros(1)
    wall = [int(x) for x in (run / "wall_s.txt").read_text().split()] if (run / "wall_s.txt").exists() else [None, None]
    out = {"run": str(run), "init": args.init, "scene": args.scene,
           "PSNR": app.get("PSNR"), "SSIM": app.get("SSIM"), "LPIPS": app.get("LPIPS"),
           "psnr_curve": psnr_curve(run / "train.log"),
           "before": {k: s0[k] for k in KEYS} | {"vert_gt_dist_mean": float(dist0.mean() * scale * 100),
                                                 "vert_gt_dist_p95": float(np.percentile(dist0, 95) * scale * 100)},
           "after": {k: s1[k] for k in KEYS} | {"vert_gt_dist_mean": float(dist1.mean() * scale * 100),
                                                "vert_gt_dist_p95": float(np.percentile(dist1, 95) * scale * 100)},
           "disp_mean": float(disp.mean()), "disp_p50": float(np.median(disp)), "disp_p95": float(np.percentile(disp, 95)),
           "disp_max": float(disp.max()), "flipped_faces": None if flip is None else int(flip.sum()),
           "flipped_share": None if flip is None else float(flip.mean()), "faces_changed": not same,
           "flip_every": tr.get("flip_every"), "flips_total": tr.get("flips_total"), "tangent_smooth": tr.get("tangent_smooth"),
           "ar_hist_before": histogram(ar0, AR_BINS), "ar_hist_after": histogram(ar1, AR_BINS),
           "ar_median_before": float(np.median(ar0)), "ar_median_after": float(np.median(ar1)),
           "ar_over5_before": float((ar0 >= 5).mean()), "ar_over5_after": float((ar1 >= 5).mean()),
           "valence_hist": {str(k): float((val == k).mean()) for k in range(3, 9)} | {">=9": float((val >= 9).mean())},
           "valence_mean": float(val.mean()), "valence_irregular_share": float((val != 6).mean()),
           "connectivity": c0, "topology_unchanged": tr["topology_unchanged"], "faces_identical": tr["faces_identical"],
           "cleanup_would_delete": tr["cleanup_would_delete"],
           "cleanup_would_delete_share": tr["cleanup_would_delete"] / tr["T0"] if tr["cleanup_would_delete"] is not None else None,
           "train_s": tr["train_s"], "train_wall_s": wall[0], "render_metrics_wall_s": wall[1],
           "gpu_peak_reserved_gib": tr["gpu_peak_reserved_gib"], "gpu_peak_allocated_gib": tr["gpu_peak_allocated_gib"],
           "gpu_smi_peak_gib": float(mem.max() / 1024), "iterations": tr["iterations"],
           "lr_triangles_points_init": tr["lr_triangles_points_init"], "frozen_vertices_unchanged": tr["frozen_vertices_unchanged"]}
    out["texture"] = args.texture
    out["curve"] = tr.get("curve")
    out["geometry_curve"] = geometry_curve(run, f, gt) if same else None   # intermediate faces are not saved
    for k in ("random_background", "vertex_freeze_until", "smooth", "smooth_kappa", "smooth_lambda", "grad_rms_calib",
              "edge_median", "ls_lambda", "ls_lr"):
        out[k] = tr.get(k)
    if disp.max() > 0:
        out["where"] = where_moved(gt, v0, v1, scale, args.texture)
    if args.texture == "patches":
        out["colour_boundary"] = colour_boundary(gt, v0, v1, f, scale, args.patch_cells, f1=f1)
    (run / "eval.json").write_text(json.dumps(out, indent=2))
    print(f"[tsplus_mesh_eval] {run}: PSNR {out['PSNR']}; Chamfer {s0['CD']:.3f} -> {s1['CD']:.3f}, NC {s0['NC']:.3f} -> "
          f"{s1['NC']:.3f}, F1@0.01 {s0['F1@0.01']:.3f} -> {s1['F1@0.01']:.3f}; disp mean {out['disp_mean']:.3f} p95 "
          f"{out['disp_p95']:.3f}; flipped {out['flipped_faces']}; V/T unchanged {out['topology_unchanged']}")


if __name__ == "__main__":
    main()
