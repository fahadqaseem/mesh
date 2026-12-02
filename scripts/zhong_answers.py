"""Prof. Zhong's questions of 20 Nov: renders of the clean-GT-points meshes, Chamfer checks, signed view of the outliers.

Usage: python scripts/zhong_answers.py render     -> docs/results/figures/2026-12-01_gt_points_meshes_{1,2}.png
       python scripts/zhong_answers.py chamfer    -> outputs/zhong_answers/chamfer.json
       python scripts/zhong_answers.py outliers   -> outputs/zhong_answers/outliers.json + figure 2026-12-01_outliers_signed.png
Set B (12 shapes). Meshes: outputs/<s>_gtsamples/mesh/meshflow_s42.ply (MeshFlow on clean GT surface samples, the
"upper bound" row of 2026-11-19_seeded_4k.md) and outputs/<s>_k4random/mesh/meshflow_s42.ply (MeshFlow on our seeded
random 4,096 points of the TSDF cloud, the "random 4,096, numpy seed 0" row). Both are already in the GT frame.
render: same camera for all three panels (input view 9 of the scene: elevation 50 deg, camera pulled back x1.3 along its ray, OpenGL c2w from
  data/scenes/<s>/gt_cam_poses.npy, yfov 40, 518 px); flat shading, visible mesh edges drawn on the MeshFlow meshes.
chamfer: protocol v1 Chamfer (scoring.score_mesh: 5,000 surface samples per mesh) recomputed and compared with the
  stored json; plus the same Chamfer on mesh vertices only, the sampling floor (two independent 5k GT samplings), the
  Chamfer at 100k samples, and the exact two-sided mean surface distance (samples of one mesh to the other's triangles).
outliers: for the 1M TSDF cloud (<s>_dense), the same 1M draw as equal_count.json (seed 0), exact unsigned distance
  (equal_count.surface_distance) and whether each point is inside the GT (Open3D compute_occupancy, ray parity).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from photo2mesh.eval.metrics import sample_surface
from photo2mesh.eval.protocol import N_CD, chamfer_hausdorff, score_mesh, unit_cube_transform
from photo2mesh.io import load_mesh, load_points_ply

sys.path.insert(0, str(Path(__file__).parent))
from equal_count import surface_distance  # noqa: E402
from make_points_queue import SET_B  # noqa: E402

O, FIG, OUT = Path("outputs"), Path("docs/results/figures"), Path("outputs/zhong_answers")
VIEW = 9
MESHES = [("GT mesh", None), ("MeshFlow on clean GT points", "_gtsamples"), ("MeshFlow on TSDF points (seeded 4,096)", "_k4random")]


def meshes(s: str) -> list[trimesh.Trimesh]:
    gt = load_mesh(Path("data/scenes") / s / "gt_normalized.ply")
    return [gt] + [load_mesh(O / f"{s}{x}" / "mesh" / "meshflow_s42.ply") for _, x in MESHES[1:]]


def render_one(m: trimesh.Trimesh, c2w: np.ndarray, size: int, edges: bool):
    import pyrender
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.35, 0.35, 0.35])
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.75, 0.78, 0.82, 1.0], doubleSided=True, roughnessFactor=0.8)
    scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(m.vertices, m.faces, process=False), material=mat, smooth=False))
    scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(40)), pose=c2w)
    scene.add(pyrender.DirectionalLight(intensity=3.0), pose=c2w)
    r = pyrender.OffscreenRenderer(size, size)
    col, depth = r.render(scene)
    r.delete()
    if not edges:
        return col, None
    f = (size / 2) / np.tan(np.deg2rad(20))
    e = m.edges_unique
    t = np.linspace(0, 1, 40)[None, :, None]
    p = (m.vertices[e[:, 0]][:, None] * (1 - t) + m.vertices[e[:, 1]][:, None] * t).reshape(-1, 3)
    x = (p - c2w[:3, 3]) @ c2w[:3, :3]
    z = -x[:, 2]
    u, v = size / 2 + f * x[:, 0] / z, size / 2 - f * x[:, 1] / z
    ok = (z > 0) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    iu, iv = u[ok].astype(int), v[ok].astype(int)
    d = depth[iv, iu]
    vis = (d > 0) & (z[ok] <= d * 1.004 + 1e-4)
    return col, (u[ok][vis], v[ok][vis])


def render(shapes: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    J = {s: json.loads((O / f"{s}_gtsamples" / "mesh" / "meshflow_s42.json").read_text()) for s in shapes}
    K = {s: json.loads((O / f"{s}_k4random" / "mesh" / "meshflow_s42.json").read_text()) for s in shapes}
    for part, sub in enumerate([x for x in (shapes[:6], shapes[6:]) if x], 1):
        fig, axes = plt.subplots(len(sub), 3, figsize=(9.6, 3.25 * len(sub)), squeeze=False)
        for i, s in enumerate(sub):
            c2w = np.load(Path("data/scenes") / s / "gt_cam_poses.npy")[VIEW].copy()
            c2w[:3, 3] *= 1.3                                  # same direction, pulled back so nothing is cut off
            ims = [render_one(m, c2w, 518, j > 0) for j, m in enumerate(meshes(s))]
            fg = np.any([(im[0] < 250).any(2) for im in ims], 0)          # one crop for the row: same view in all panels
            ys, xs = np.nonzero(fg)
            h = int(max(np.ptp(ys), np.ptp(xs)) / 2 * 1.08) + 4
            cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
            for j, (m, (col, ed), (lab, _)) in enumerate(zip(meshes(s), ims, MESHES)):
                ax = axes[i, j]
                ax.imshow(col)
                if ed is not None:
                    ax.scatter(ed[0], ed[1], s=0.25, c="#1f2a44", marker=".", linewidths=0, rasterized=True)
                ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy + h, cy - h)
                ax.set_axis_off()
                if j == 0:
                    t = f"{s}\nGT: {len(m.vertices):,} V, {len(m.faces):,} F"
                else:
                    r = (J if j == 1 else K)[s]
                    t = f"{lab}\n{r['V']:,} V, {r['F']:,} F, Chamfer {r['CD']:.2f}"
                ax.set_title(t, fontsize=8, loc="left")
        fig.tight_layout()
        fig.savefig(FIG / f"2026-12-01_gt_points_meshes_{part}.png", dpi=100)
        plt.close(fig)
        print(f"[render] part {part}: {sub}", flush=True)


def norm(m: trimesh.Trimesh, gt: trimesh.Trimesh) -> trimesh.Trimesh:
    c, s = unit_cube_transform(gt)
    return trimesh.Trimesh((m.vertices - c) * s, m.faces, process=False)


def chamfer(shapes: list[str]) -> dict:
    res = {}
    for s in shapes:
        gt, *ms = meshes(s)
        gn = norm(gt, gt)
        g5 = sample_surface(gn, N_CD, seed=1)[0]
        g100 = sample_surface(gn, 100_000, seed=1)[0]
        floor = 100 * chamfer_hausdorff(sample_surface(gn, N_CD, seed=2)[0], g5)[0]
        floor100 = 100 * chamfer_hausdorff(sample_surface(gn, 100_000, seed=2)[0], g100)[0]
        res[s] = {"GT_V": int(len(gt.vertices)), "GT_F": int(len(gt.faces)), "floor_5k": floor, "floor_100k": floor100}
        for (lab, x), m in zip(MESHES[1:], ms):
            stored = json.loads((O / f"{s}{x}" / "mesh" / "meshflow_s42.json").read_text())
            mm = trimesh.Trimesh(m.vertices, m.faces)                       # as score_mesh: merged vertices
            pn = norm(mm, gt)
            again = score_mesh(m, gt)["CD"]
            vert = 100 * chamfer_hausdorff(pn.vertices, g5)[0]
            s100 = 100 * chamfer_hausdorff(sample_surface(pn, 100_000, seed=0)[0], g100)[0]
            a = surface_distance(sample_surface(pn, 100_000, seed=0)[0], gn)     # mesh -> GT triangles, exact
            b = surface_distance(g100, pn)                                       # GT -> mesh triangles, exact
            res[s][x] = {"V": int(len(mm.vertices)), "F": int(len(mm.faces)), "CD_stored": stored["CD"], "CD_again": again,
                         "CD_vertices": vert, "CD_100k": s100, "exact_mesh_to_gt": float(100 * a.mean()),
                         "exact_gt_to_mesh": float(100 * b.mean()), "exact_2sided": float(100 * (a.mean() + b.mean())),
                         "gt_to_mesh_p95": float(100 * np.percentile(b, 95))}
        print(f"[chamfer] {s}: floor {floor:.2f}  GT pts mesh {res[s]['_gtsamples']['CD_again']:.2f} "
              f"(vertices {res[s]['_gtsamples']['CD_vertices']:.2f}, exact {res[s]['_gtsamples']['exact_2sided']:.2f})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chamfer.json").write_text(json.dumps(res, indent=2))
    return res


def inside(points: np.ndarray, g: trimesh.Trimesh) -> np.ndarray:
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.asarray(g.vertices, np.float32)), o3d.core.Tensor(np.asarray(g.faces, np.uint32)))
    return sc.compute_occupancy(o3d.core.Tensor(points.astype(np.float32)), nsamples=5).numpy() > 0.5


def outliers(shapes: list[str], example: str) -> dict:
    res = {}
    for s in shapes:
        gt = load_mesh(Path("data/scenes") / s / "gt_normalized.ply")
        gn = norm(gt, gt)
        c, sc = unit_cube_transform(gt)
        pts = load_points_ply(O / f"{s}_dense" / "align" / "points_aligned.ply")["points"].astype(np.float64)
        idx = np.random.default_rng(0).choice(len(pts), 1_000_000, replace=len(pts) < 1_000_000)
        p = (pts[idx] - c) * sc
        d = surface_distance(p, gn)
        ins = inside(p, gn)
        stored = json.loads((O / f"{s}_dense" / "eval" / "equal_count.json").read_text())
        o2 = d > 0.02
        res[s] = {"watertight": bool(gt.is_watertight), "out@0.02": float(100 * o2.mean()),
                  "out@0.02_stored": stored["out@0.02"], "out@0.01": float(100 * (d > 0.01).mean()),
                  "inside_share_all": float(100 * ins.mean()), "inside_share_of_out@0.02": float(100 * ins[o2].mean()),
                  "inside_share_of_out@0.01": float(100 * ins[d > 0.01].mean()),
                  "out@0.02_inside": float(100 * (o2 & ins).mean()), "out@0.02_outside": float(100 * (o2 & ~ins).mean())}
        print(f"[outliers] {s}: > 0.02 {res[s]['out@0.02']:.1f}% (stored {stored['out@0.02']:.1f}), of which inside "
              f"{res[s]['inside_share_of_out@0.02']:.1f}%  watertight {res[s]['watertight']}", flush=True)
        if s == example:
            fig_outliers(s, p, d, ins)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "outliers.json").write_text(json.dumps(res, indent=2))
    return res


def fig_outliers(s: str, p: np.ndarray, d: np.ndarray, ins: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sd = np.where(ins, -d, d)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    bins = np.linspace(-0.08, 0.08, 161)
    a.hist(np.clip(sd, -0.08, 0.08), bins=bins, color="#9aa5b1")
    for t, ls in [(0.01, ":"), (0.02, "--")]:
        for sg in (-1, 1):
            a.axvline(sg * t, color="#333", ls=ls, lw=1)
    a.set_yscale("log")
    a.set_xlabel("distance to the GT surface, negative = point inside the GT (fraction of the object size)")
    a.set_ylabel("points (of 1,000,000)")
    o = d > 0.02
    a.set_title(f"{s}, TSDF cloud: outliers > 0.02 = {100 * o.mean():.1f}%; inside {100 * (o & ins).mean():.1f}%, "
                f"outside {100 * (o & ~ins).mean():.1f}%", fontsize=9, loc="left")
    a.text(-0.075, a.get_ylim()[1] * 0.3, "inside", fontsize=9)
    a.text(0.055, a.get_ylim()[1] * 0.3, "outside", fontsize=9)
    o = d > 0.02
    # horizontal slice (y is up in gt_normalized.ply) through the median height, coloured by class
    ys = np.arange(-0.48, 0.49, 0.01)                           # the 0.02-thick slice with the most inside outliers
    yc = ys[int(np.argmax([((np.abs(p[:, 1] - y) < 0.01) & o & ins).sum() for y in ys]))]
    k = np.abs(p[:, 1] - yc) < 0.01
    cls = [("within 0.02", ~o, "#c9c9c9"), ("outlier, outside", o & ~ins, "#d9534f"), ("outlier, inside", o & ins, "#2a78d6")]
    for lab, m, col in cls:
        q = p[k & m]
        b.scatter(q[:, 0], q[:, 2], s=0.6, c=col, label=f"{lab} ({(k & m).sum():,})", rasterized=True, linewidths=0)
    b.set_aspect("equal")
    b.set_title(f"slice 0.02 thick at y = {yc:+.2f} (most inside outliers), from above", fontsize=9, loc="left")
    b.legend(fontsize=8, markerscale=8, frameon=False, loc="upper right")
    b.set_xticks([]); b.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "2026-12-01_outliers_signed.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "chamfer", "outliers"])
    ap.add_argument("--shapes", nargs="*", default=None)
    ap.add_argument("--example", default="thingi_94668")
    args = ap.parse_args()
    shapes = args.shapes or SET_B
    {"render": render, "chamfer": chamfer, "outliers": lambda x: outliers(x, args.example)}[args.what](shapes)


if __name__ == "__main__":
    main()
