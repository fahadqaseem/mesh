"""Route A report: tables and figures from the runs of slurm/tsplus_routeA.sbatch.

Usage (p2m env, CPU, ~1 min per figure):
    python scripts/tsplus_report.py --root outputs/tsplus_routeA --shapes "105924 697228 77949" \
        [--out docs/results/2026-12-10_routeA_tsplus.md] [--no-figures]
Reads <root>/thingi_<id>/{init_<input>.json, <input>_<E>/eval.json, TS+ test renders}. Writes the report (the
hand-written summary between <!-- interp --> and <!-- /interp --> is kept), outputs/tsplus_routeA_summary.json and one
figure per shape and start mesh, docs/results/figures/<date>_routeA_<shape>_<input>.jpg, all on the held-out view where
the object covers the most pixels:
  row 1: MeshFlow start mesh | TS+ E2 mesh (flat-shaded, edges drawn) | E2 vertex displacement on the E2 mesh;
  row 2: zoom on the window of largest in-surface vertex movement (start | E2 | held-out photo);
  row 3: held-out photo | E1 render (vertices frozen) | E2 render (TS+'s own renders).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from photo2mesh.eval.protocol import unit_cube_transform
from photo2mesh.io import load_mesh
from photo2mesh.viz import project, rasterize, render_mesh

INPUTS = {"tsdf": "TSDF cloud (pipeline)", "gtref": "clean GT points (reference)"}
RUNS = ("E1", "E2")
DATE = "2026-12-10"


def noise_reference(lr0: float, iterations: int, start: int = 1000, max_steps: int = 30_000, dims: int = 3) -> float:
    """Mean |displacement| (world units) that Adam gives a vertex whose gradients are pure noise, at TS+'s vertex learning
    rate (0 before `start`, then exponential decay lr0 -> lr0 / 100 over max_steps; scene/triangle_model.py:308-326).
    Adam's momentum-filtered step for independent noise has per-axis variance ~lr^2 per step, so the per-axis spread is
    sigma = sqrt(sum lr_t^2) and the mean length of a `dims`-D Gaussian step is sigma * sqrt(2) G((d+1)/2) / G(d/2):
    sigma * sqrt(8 / pi) in 3D, sigma * sqrt(2 / pi) in 1D (motion along a fixed normal)."""
    from math import gamma
    t = np.arange(start, iterations + 1)
    a = np.clip(t / max_steps, 0.0, 1.0)
    lr = np.exp(np.log(lr0) * (1 - a) + np.log(lr0 / 100) * a)
    return float(np.sqrt((lr ** 2).sum()) * np.sqrt(2) * gamma((dims + 1) / 2) / gamma(dims / 2))


def tri_area(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area of every triangle."""
    t = v[f]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def motion(init: Path, run: Path, ev: dict, gt_area: float | None = None) -> dict | None:
    """Is the E2 vertex motion a coherent field or per-vertex noise? Lengths in world units and in start edge lengths;
    mean cosine between the displacements of the two ends of every edge (0 = unrelated, 1 = rigid), against the same
    for randomly re-paired vertices; the pure-noise reference of noise_reference(). Also the surface area of the start
    and E2 meshes over the GT area (folds add area), and the share of the E2 area that TS+'s final clean-up would
    delete (triangles never in front in any training view)."""
    if not (init.exists() and (run / "tsplus_mesh.npz").exists()):
        return None
    a, b = np.load(init), np.load(run / "tsplus_mesh.npz")
    v0, v1, f = a["vertices"].astype(np.float64), b["vertices"].astype(np.float64), a["faces"]
    d = v1 - v0
    n = np.linalg.norm(d, axis=1)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    edge = float(np.median(np.linalg.norm(v0[e[:, 0]] - v0[e[:, 1]], axis=1)))
    ok = (n[e[:, 0]] > 0) & (n[e[:, 1]] > 0)
    if not ok.any():
        return None
    i, j = e[ok, 0], e[ok, 1]
    k = np.random.default_rng(0).permutation(len(d))[i]
    cos = (d[i] * d[j]).sum(1) / (n[i] * n[j])
    cos_rand = (d[k] * d[j]).sum(1) / (np.maximum(n[k], 1e-30) * n[j])
    ref = noise_reference(ev["lr_triangles_points_init"], ev["iterations"])
    a0, a1 = tri_area(v0, f), tri_area(v1, f)
    cw = run / "cleanup_would_delete.npy"
    hidden = float(a1[np.load(cw)].sum() / a1.sum()) if cw.exists() else None
    area = {"area_start": float(a0.sum()), "area_e2": float(a1.sum()), "area_e2_hidden_share": hidden,
            "gt_area": gt_area, "area_start_over_gt": float(a0.sum() / gt_area) if gt_area else None,
            "area_e2_over_gt": float(a1.sum() / gt_area) if gt_area else None}
    return {**area, "edge_median": edge, "disp_mean": float(n.mean()), "disp_median_edges": float(np.median(n) / edge),
            "moved_over_one_edge": float((n > edge).mean()), "neighbour_cos": float(cos.mean()),
            "neighbour_cos_random_pairs": float(cos_rand.mean()), "noise_reference_mean": ref,
            "disp_mean_over_noise_reference": float(n.mean() / ref)}


def load(root: Path, shapes: list[str]) -> dict:
    out = {}
    for s in shapes:
        nc = root / s / "normal_check.json"                             # scripts/tsplus_normal_check.py
        if nc.exists():
            r = json.loads(nc.read_text())
            out[(s, "normals", "check")] = {k: r[k] for k in ("as_used", "sign_flips_cos_mean", "best_flip")}
        for inp in INPUTS:
            meta = root / s / f"init_{inp}.json"
            if not meta.exists():
                continue
            out[(s, inp, "init")] = json.loads(meta.read_text())
            for e in RUNS:
                f = root / s / f"{inp}_{e}" / "eval.json"
                if f.exists():
                    out[(s, inp, e)] = json.loads(f.read_text())
                    if e == "E2":
                        g = load_mesh(Path("data/scenes_low") / s / "gt_normalized.ply")
                        m = motion(root / s / f"init_{inp}.npz", root / s / f"{inp}_{e}", out[(s, inp, e)],
                                   float(tri_area(np.asarray(g.vertices, np.float64), np.asarray(g.faces)).sum()))
                        if m:
                            out[(s, inp, e)]["motion"] = m
    return out


def f2(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def arrow(a, b, d=2, lower_better=True):
    if a is None or b is None:
        return "-"
    delta = b - a
    return f"{a:.{d}f} → {b:.{d}f} ({'+' if delta >= 0 else ''}{delta:.{d}f})"


def tables(R: dict, shapes: list[str]) -> list[str]:
    L = []
    rows = [(s, inp) for s in shapes for inp in INPUTS if (s, inp, "E2") in R or (s, inp, "E1") in R]

    L += ["### Held-out views (12 views never used for training): TS+'s own render.py + metrics.py", "",
          "| shape | start mesh | V / T | E1 PSNR | E1 SSIM | E1 LPIPS | E2 PSNR | E2 SSIM | E2 LPIPS |", "|---|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        a, b = R.get((s, inp, "E1"), {}), R.get((s, inp, "E2"), {})
        c = (a or b)["connectivity"]
        L.append(f"| {s} | {INPUTS[inp]} | {c['V']:,} / {c['T']:,} | {f2(a.get('PSNR'))} | {f2(a.get('SSIM'), 3)} | "
                 f"{f2(a.get('LPIPS'), 3)} | {f2(b.get('PSNR'))} | {f2(b.get('SSIM'), 3)} | {f2(b.get('LPIPS'), 3)} |")
    for inp in INPUTS:
        a = [R[(s, inp, "E1")] for s in shapes if (s, inp, "E1") in R]
        b = [R[(s, inp, "E2")] for s in shapes if (s, inp, "E2") in R]
        if a and b and len(a) == len(b) == len(shapes):
            m = lambda xs, k: float(np.mean([x[k] for x in xs]))
            L.append(f"| **mean** | {INPUTS[inp]} | | {m(a, 'PSNR'):.2f} | {m(a, 'SSIM'):.3f} | {m(a, 'LPIPS'):.3f} | "
                     f"{m(b, 'PSNR'):.2f} | {m(b, 'SSIM'):.3f} | {m(b, 'LPIPS'):.3f} |")

    L += ["", "### Geometry against the true mesh (protocol v1; E1 keeps the start geometry, so start = E1)", "",
          "| shape | start mesh | Chamfer start → E2 | Hausdorff start → E2 | NC start → E2 | F1@0.01 start → E2 | "
          "precision@0.01 start → E2 | recall@0.01 start → E2 | F1@0.02 start → E2 | "
          "vertex-to-GT mean start → E2 | vertex-to-GT p95 start → E2 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        b = R.get((s, inp, "E2"))
        if not b:
            continue
        x, y = b["before"], b["after"]
        L.append(f"| {s} | {INPUTS[inp]} | {arrow(x['CD'], y['CD'])} | {arrow(x['HD'], y['HD'], 1)} | {arrow(x['NC'], y['NC'], 3)} | "
                 f"{arrow(x['F1@0.01'], y['F1@0.01'], 3)} | {arrow(x['P@0.01'], y['P@0.01'], 3)} | {arrow(x['R@0.01'], y['R@0.01'], 3)} | "
                 f"{arrow(x['F1@0.02'], y['F1@0.02'], 3)} | "
                 f"{arrow(x['vert_gt_dist_mean'], y['vert_gt_dist_mean'])} | {arrow(x['vert_gt_dist_p95'], y['vert_gt_dist_p95'])} |")
    for inp in INPUTS:
        b = [R[(s, inp, "E2")] for s in shapes if (s, inp, "E2") in R]
        if len(b) == len(shapes):
            m = lambda k, w: float(np.mean([x[w][k] for x in b]))
            L.append(f"| **mean** | {INPUTS[inp]} | {arrow(m('CD', 'before'), m('CD', 'after'))} | "
                     f"{arrow(m('HD', 'before'), m('HD', 'after'), 1)} | "
                     f"{arrow(m('NC', 'before'), m('NC', 'after'), 3)} | {arrow(m('F1@0.01', 'before'), m('F1@0.01', 'after'), 3)} | "
                     f"{arrow(m('P@0.01', 'before'), m('P@0.01', 'after'), 3)} | {arrow(m('R@0.01', 'before'), m('R@0.01', 'after'), 3)} | "
                     f"{arrow(m('F1@0.02', 'before'), m('F1@0.02', 'after'), 3)} | "
                     f"{arrow(m('vert_gt_dist_mean', 'before'), m('vert_gt_dist_mean', 'after'))} | "
                     f"{arrow(m('vert_gt_dist_p95', 'before'), m('vert_gt_dist_p95', 'after'))} |")

    L += ["", "### How the mesh changed in E2 (×100 = % of the object's largest extent)", "",
          "| shape | start mesh | displacement mean / p95 / max | along GT normal / along surface (mean) | flipped faces | "
          "aspect ratio median start → E2 | faces with aspect ratio ≥ 5 start → E2 | HD-PEA G start → E2 |", "|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        b = R.get((s, inp, "E2"))
        if not b:
            continue
        w = b.get("where", {})
        L.append(f"| {s} | {INPUTS[inp]} | {b['disp_mean']:.3f} / {b['disp_p95']:.3f} / {b['disp_max']:.3f} | "
                 f"{f2(w.get('disp_normal_mean'), 3)} / {f2(w.get('disp_tangent_mean'), 3)} | "
                 f"{b['flipped_faces']} ({100 * b['flipped_share']:.2f}%) | {arrow(b['ar_median_before'], b['ar_median_after'])} | "
                 f"{arrow(100 * b['ar_over5_before'], 100 * b['ar_over5_after'], 1)}% | "
                 f"{arrow(b['before']['G'], b['after']['G'], 3)} |")

    L += ["", "### Triangle aspect ratio R / (2r) (1 = equilateral), share of faces per bin, start → E2", ""]
    bins = None
    for s, inp in rows:
        b = R.get((s, inp, "E2"))
        if not b:
            continue
        if bins is None:
            bins = list(b["ar_hist_before"])
            L += ["| shape | start mesh | " + " | ".join(bins) + " |", "|---|---|" + "---|" * len(bins)]
        L.append(f"| {s} | {INPUTS[inp]} | " + " | ".join(
            f"{100 * b['ar_hist_before'][k]:.1f} → {100 * b['ar_hist_after'][k]:.1f}" for k in bins) + " |")

    L += ["", "### Connectivity (identical at the start and the end of every run: checked) and valence", "",
          "| shape | start mesh | MeshFlow output V / F → cleaned | components | boundary edges | non-manifold edges | "
          "triangles per vertex | valence mean | valence ≠ 6 | valence 3/4/5/6/7/8/≥9 (%) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        a = R.get((s, inp, "E2")) or R.get((s, inp, "E1"))
        c, cl, vh = a["connectivity"], R[(s, inp, "init")]["clean"], a["valence_hist"]
        L.append(f"| {s} | {INPUTS[inp]} | {cl['V_in']:,} / {cl['F_in']:,} → {c['V']:,} / {c['T']:,} | {c['components']} | "
                 f"{c['boundary_edges']} | {c['nonmanifold_edges']} | {c['tri_per_vertex']:.2f} | {a['valence_mean']:.2f} | "
                 f"{100 * a['valence_irregular_share']:.0f}% | " + "/".join(f"{100 * v:.0f}" for v in vh.values()) + " |")

    L += ["", "### Run checks and cost", "",
          "| shape | start mesh | run | V, T unchanged, faces identical | final clean-up would delete | train | render + metrics | "
          "GPU peak (PyTorch reserved / nvidia-smi) |", "|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        for e in RUNS:
            r = R.get((s, inp, e))
            if not r:
                continue
            frozen = "" if r["frozen_vertices_unchanged"] is None else (", vertices bit-identical" if r["frozen_vertices_unchanged"] else ", VERTICES MOVED")
            L.append(f"| {s} | {INPUTS[inp]} | {e} | {'yes' if r['topology_unchanged'] and r['faces_identical'] else 'NO'}{frozen} | "
                     f"{r['cleanup_would_delete']:,} ({100 * r['cleanup_would_delete_share']:.1f}%) | {r['train_s'] / 60:.1f} min | "
                     f"{f2(r['render_metrics_wall_s'], 0)} s | {r['gpu_peak_reserved_gib']:.2f} / {r['gpu_smi_peak_gib']:.2f} GiB |")

    L += ["", "### Where the vertices moved in E2", "",
          "Creases = GT edges with a dihedral angle above 30°. \"Near\" = within 2% of the object size at the start. "
          "cos = mean cosine between a moved vertex's in-surface displacement and the direction to its nearest crease "
          "point (or the direction of increasing colour contrast); 0 = no preference. Colour = the analytic procedural "
          "texture of our renders (smooth 3D sines: no sharp colour edges exist).", "",
          "| shape | start mesh | near-crease vertices | distance to crease start → E2 | moved closer | cos toward crease | "
          "Spearman (in-surface move, crease proximity) | Spearman (in-surface move, colour gradient) | cos toward colour contrast | "
          "mean move: top-10% colour gradient / other vertices |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        b = R.get((s, inp, "E2"))
        w = (b or {}).get("where")
        if not w:
            continue
        L.append(f"| {s} | {INPUTS[inp]} | {w.get('crease_vertices', 0)} | {arrow(w.get('crease_dist_before'), w.get('crease_dist_after'), 3)} | "
                 f"{f2(None if w.get('crease_closer_share') is None else 100 * w['crease_closer_share'], 0)}% | "
                 f"{f2(w.get('crease_cos_tangent_mean'), 3)} | {f2(w.get('spearman_tangent_vs_crease_proximity'), 3)} | "
                 f"{f2(w.get('spearman_tangent_vs_colour_grad'), 3)} | {f2(w.get('colour_cos_tangent_mean'), 3)} | "
                 f"{w['disp_top10pct_colour_grad']:.3f} / {w['disp_other_vertices']:.3f} |")

    L += ["", "### Is the E2 vertex motion a coherent field or noise?", "",
          "Lengths in world units of the scene and in median start edge lengths. Neighbour cos = mean cosine between the "
          "displacements of the two ends of an edge (1 = they move together, 0 = unrelated); random pairs = the same "
          "for randomly re-paired vertices. Noise reference = the mean move Adam gives a vertex whose gradients are pure "
          "noise at TS+'s vertex learning rate (0.0015 → 0.000015 world units per step, exponential, from iteration "
          "1,000; `noise_reference()` in `scripts/tsplus_report.py`).", "",
          "| shape | start mesh | median start edge | mean move | median move (edges) | vertices moved > 1 edge | "
          "neighbour cos (random pairs) | noise reference mean move | mean move / reference | "
          "surface area / GT area, start → E2 | E2 area never in front |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, inp in rows:
        m = (R.get((s, inp, "E2")) or {}).get("motion")
        if m:
            L.append(f"| {s} | {INPUTS[inp]} | {m['edge_median']:.4f} | {m['disp_mean']:.4f} | {m['disp_median_edges']:.1f} | "
                     f"{100 * m['moved_over_one_edge']:.0f}% | {m['neighbour_cos']:.3f} ({m['neighbour_cos_random_pairs']:.3f}) | "
                     f"{m['noise_reference_mean']:.4f} | {m['disp_mean_over_noise_reference']:.2f} | "
                     f"{f2(m['area_start_over_gt'])} → {f2(m['area_e2_over_gt'])} | "
                     f"{f2(None if m['area_e2_hidden_share'] is None else 100 * m['area_e2_hidden_share'], 0)}% |")

    L += ["", "### Normal supervision check (`scripts/tsplus_normal_check.py`)", "",
          "TS+ compares its rendered normal (camera frame, x right / y down / z forward, flipped to face the camera) "
          "with the Metric3D map as Metric3D outputs it (loss 1 - cos, weight 0.05 from iteration 5,000). Here the GT "
          "mesh's normals, rendered in that convention for the 12 training views, against our Metric3D maps; the sign "
          "flips test the convention (the identity +++ should win).", "",
          "| shape | object pixels | mean cos | TS+ normal loss | angle p50 | angle p90 | < 30° | best of 8 sign flips (cos) |",
          "|---|---|---|---|---|---|---|---|"]
    for s in shapes:
        c = R.get((s, "normals", "check"))
        if c:
            a = c["as_used"]
            L.append(f"| {s} | {a['pixels']:,} | {a['cos_mean']:.3f} | {a['ts_loss']:.3f} | {a['angle_p50']:.1f}° | "
                     f"{a['angle_p90']:.1f}° | {100 * a['share_under_30deg']:.0f}% | {c['best_flip']} "
                     f"({c['sign_flips_cos_mean'][c['best_flip']]:.3f}) |")

    its = [1000, 5000, 10000, 20000, 25000, 30000]
    L += ["", "### Held-out PSNR during training (TS+'s training_report, every 1000 iterations)", "",
          "| shape | start mesh | run | " + " | ".join(f"it {i:,}" for i in its) + " |", "|---|---|---|" + "---|" * len(its)]
    for s, inp in rows:
        for e in RUNS:
            r = R.get((s, inp, e))
            if r:
                c = {int(k): v for k, v in r["psnr_curve"].items()}
                L.append(f"| {s} | {INPUTS[inp]} | {e} | " + " | ".join(f2(c.get(i)) for i in its) + " |")
    return L


def test_view(scene: Path, run: Path) -> tuple[int, str]:
    """Held-out view with the most object pixels: (index in transforms_test.json, image name)."""
    frames = json.loads((scene / "transforms_test.json").read_text())["frames"]
    cover = [(np.asarray(Image.open(scene / f"{fr['file_path']}.png").convert("RGB")) < 250).any(2).mean() for fr in frames]
    k = int(np.argmax(cover))
    return k, Path(frames[k]["file_path"]).name


def render_dir(run: Path) -> Path:
    return sorted((run / "test").glob("ours_*"), key=lambda p: int(p.name.split("_")[1]))[-1] / "renders"


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit; zero for unused vertices)."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v, dtype=np.float64)
    for i in range(3):
        np.add.at(vn, f[:, i], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def zoom_window(v0: np.ndarray, f: np.ndarray, move: np.ndarray, c2w: np.ndarray, size: int, half: int) -> tuple[int, int]:
    """Centre (x, y) in pixels of the square window (half-size `half`) whose visible start vertices have the largest
    mean `move`; the window holds at least 25 visible vertices and is at least 85% covered by the object."""
    uv, z = project(v0, c2w, size)
    zbuf, _, _ = rasterize(v0, f, c2w, size)
    ij = np.floor(uv).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < size) & (ij[:, 1] >= 0) & (ij[:, 1] < size) & (z > 0)
    vis = np.zeros(len(v0), bool)
    vis[ok] = z[ok] <= zbuf[ij[ok, 1], ij[ok, 0]] * 1.01
    p, m = uv[vis], move[vis]
    integ = np.pad(np.isfinite(zbuf).cumsum(0).cumsum(1), ((1, 0), (1, 0)))     # object pixels, summed-area table

    def coverage(c: np.ndarray) -> float:
        x0, y0 = int(c[0]) - half, int(c[1]) - half
        x1, y1 = x0 + 2 * half, y0 + 2 * half
        if x0 < 0 or y0 < 0 or x1 > size or y1 > size:
            return 0.0
        return (integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]) / (2 * half) ** 2

    cand = p[np.random.default_rng(0).permutation(len(p))[:2000]]
    best, centre = -1.0, p.mean(0) if len(p) else np.array([size / 2, size / 2])
    for c in cand:
        inside = (np.abs(p - c) < half).all(1)
        if inside.sum() >= 25 and m[inside].mean() > best and coverage(c) >= 0.85:
            best, centre = m[inside].mean(), c
    return int(round(centre[0])), int(round(centre[1]))


def zoom_camera(c2w: np.ndarray, size: int, zx: float, zy: float, zh: float, yfov_deg: float = 40.0) -> tuple[np.ndarray, float]:
    """Camera turned about its centre to look through pixel (zx, zy), with the field of view of the window of
    half-size zh: (c2w, yfov in degrees). Renders the window at full resolution instead of upscaling a crop."""
    f = (size / 2) / np.tan(np.deg2rad(yfov_deg) / 2)
    d = np.array([(zx - size / 2) / f, -(zy - size / 2) / f, -1.0])
    z = -d / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    out = np.array(c2w, dtype=np.float64)
    out[:3, :3] = out[:3, :3] @ np.stack([x, np.cross(z, x), z], axis=1)
    return out, float(np.rad2deg(2 * np.arctan(zh / f)))


def figure(root: Path, s: str, inp: str, scene_dir: Path, gt_scene: Path, out: Path) -> str | None:
    """One 3 x 3 figure for one shape and one start mesh; returns the held-out view's name (None if no E2 run)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    run2, run1 = root / s / f"{inp}_E2", root / s / f"{inp}_E1"
    if not (run2 / "tsplus_mesh.npz").exists():
        return None
    k, name = test_view(scene_dir, run2)
    c2w = np.array(json.loads((scene_dir / "transforms_test.json").read_text())["frames"][k]["transform_matrix"])
    _, scale = unit_cube_transform(load_mesh(gt_scene / "gt_normalized.ply"))
    size = 1036
    a, b = np.load(root / s / f"init_{inp}.npz"), np.load(run2 / "tsplus_mesh.npz")
    v0, v1, f = a["vertices"].astype(np.float64), b["vertices"].astype(np.float64), a["faces"]
    d = v1 - v0
    disp = np.linalg.norm(d, axis=1) * scale * 100
    n0 = vertex_normals(v0, f)
    tang = np.linalg.norm(d - (d * n0).sum(1, keepdims=True) * n0, axis=1) * scale * 100
    vmax = float(np.percentile(disp, 99)) or 1.0
    cmap = matplotlib.colormaps["magma_r"]
    wire0 = render_mesh(v0, f, c2w, size, wire=True)
    wire1 = render_mesh(v1, f, c2w, size, wire=True)
    heat = render_mesh(v1, f, c2w, size, vertex_rgb=cmap(np.clip(disp / vmax, 0, 1))[:, :3])
    img = lambda path: np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)) / 255.0
    photo = img(scene_dir / "test" / f"{name}.png")
    rend = lambda run: img(render_dir(run) / f"{k:05d}.png") if render_dir_ok(run) else np.ones((size, size, 3))
    r1, r2 = rend(run1), rend(run2)
    fg = np.any([(im < 0.98).any(2) for im in (wire0, wire1, photo)], 0)
    ys, xs = np.nonzero(fg)
    h = int(max(np.ptp(ys), np.ptp(xs)) / 2 * 1.06) + 6
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    zh = max(int(0.22 * h), 24)
    zx, zy = zoom_window(v0, f, tang, c2w, size, zh)
    zc, zfov = zoom_camera(c2w, size, zx, zy, zh)
    zs = 640
    zoom0 = render_mesh(v0, f, zc, zs, yfov_deg=zfov, wire=True)
    zoom1 = render_mesh(v1, f, zc, zs, yfov_deg=zfov, wire=True)
    e1j = json.loads((run1 / "eval.json").read_text()) if (run1 / "eval.json").exists() else {}
    e2j = json.loads((run2 / "eval.json").read_text())
    pv = lambda run: view_psnr(run, k)
    w = e2j.get("where") or {}
    panels = [
        (wire0, f"MeshFlow start mesh\n{len(v0):,} V, {len(f):,} T; Chamfer {e2j['before']['CD']:.2f}", True, False),
        (wire1, f"TS+ E2: vertices moved, same faces\nChamfer {e2j['after']['CD']:.2f}; flipped faces {e2j['flipped_faces']}", True, False),
        (heat, f"E2 displacement (% of object size)\nmean {e2j['disp_mean']:.2f}, p95 {e2j['disp_p95']:.2f}; "
               f"in-surface mean {f2(w.get('disp_tangent_mean'))}", False, False),
        (zoom0, "zoom: MeshFlow start mesh", False, None),
        (zoom1, "zoom: TS+ E2", False, None),
        (photo, f"zoom: held-out photo {name}", False, True),
        (photo, f"held-out photo {name} (not used in training)", False, False),
        (r1, f"E1 render (vertices frozen)\nPSNR this view {f2(pv(run1))}, 12-view mean {f2(e1j.get('PSNR'))}", False, False),
        (r2, f"E2 render (vertices moved)\nPSNR this view {f2(pv(run2))}, 12-view mean {f2(e2j.get('PSNR'))}", False, False),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.9, 13.6))
    for ax, (im, title, box, zoom) in zip(axes.ravel(), panels):
        ax.imshow(im)
        if zoom is None:                                     # rendered zoom: show the whole image
            ax.set_xlim(0, im.shape[1])
            ax.set_ylim(im.shape[0], 0)
        else:
            (x0, y0, r) = (zx, zy, zh) if zoom else (cx, cy, h)
            ax.set_xlim(x0 - r, x0 + r)
            ax.set_ylim(y0 + r, y0 - r)
        ax.set_axis_off()
        ax.set_title(title, fontsize=9, loc="left")
        if box:
            ax.add_patch(Rectangle((zx - zh, zy - zh), 2 * zh, 2 * zh, fill=False, ec="#d62728", lw=1.3))
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, vmax), cmap=cmap)
    fig.colorbar(sm, ax=axes[0, 2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)
    fig.suptitle(f"{s}, start mesh from the {INPUTS[inp]}. Route A: Triangle Splatting+ from the MeshFlow mesh, faces fixed.\n"
                 f"Held-out view {name}. Red box: the zoom, the window where the vertices moved most within the surface.",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.2)
    fig.savefig(out, dpi=120, pil_kwargs={"quality": 90})
    plt.close(fig)
    return name


def render_dir_ok(run: Path) -> bool:
    return run.exists() and any((run / "test").glob("ours_*/renders"))


def view_psnr(run: Path, k: int) -> float | None:
    """PSNR of test view k from TS+'s metrics.py per_view.json, if present."""
    f = run / "per_view.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    m = d[sorted(d, key=lambda x: int(x.split("_")[1]))[-1]].get("PSNR", {})
    return m.get(f"{k:05d}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/tsplus_routeA")
    ap.add_argument("--shapes", default="105924 697228 77949")
    ap.add_argument("--out", default=f"docs/results/{DATE}_routeA_tsplus.md")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    root, shapes = Path(args.root), [f"thingi_{i}" for i in args.shapes.split()]
    R = load(root, shapes)
    Path("outputs/tsplus_routeA_summary.json").write_text(json.dumps({"|".join(k): v for k, v in R.items()}, indent=1))
    L = [f"# Route A: Triangle Splatting+ started from the MeshFlow mesh, topology fixed ({DATE})", "",
         "<!-- interp -->", "<!-- /interp -->", "",
         "## Tables", "", "Generated by `scripts/tsplus_report.py` from the runs of `slurm/tsplus_routeA.sbatch`; the "
         "summary above is written by hand. Design: `docs/ts_plus_meshflow_adapter.md`.", ""]
    L += tables(R, shapes)
    L += ["", "## Figures", ""]
    fig_dir = Path("docs/results/figures")
    for s in shapes:
        for inp in INPUTS:
            out = fig_dir / f"{DATE}_routeA_{s}_{inp}.jpg"
            name = None if args.no_figures else figure(root, s, inp, root / s / "scene", Path("data/scenes_low") / s, out)
            if name or out.exists():
                L += [f"**{s}, start mesh from {INPUTS[inp]}**", "", f"![{s} {inp}](figures/{out.name})", ""]
            print(f"[tsplus_report] {s} {inp}: figure {'written' if name else 'skipped'}", flush=True)
    out = Path(args.out)
    text = "\n".join(L) + "\n"
    if out.exists() and "<!-- interp -->" in out.read_text():          # keep the hand-written summary
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        text = text.replace("<!-- interp -->\n<!-- /interp -->", keep, 1)
    out.write_text(text)
    print(f"[tsplus_report] {len(R)} entries -> {out}")


if __name__ == "__main__":
    main()
