"""Score the connectivity repair of plan item B (11 Dec, second part): e5nf's final vertices with the run's own faces,
with edge-flipped faces and with faces from ball pivoting (scripts/connectivity_repair.py), on the colour-patch shape
and its control (procedural texture), both starts. Reference rows: the start mesh and a5 (the main variant).

Per mesh: faces, vertices used, flipped faces (against the start; defined only while the faces are the start's),
folds (an interior edge whose two faces lie on the same side of it, seen along the GT normal at the edge's closest GT
point: the faces overlap; winding-free, so it also applies to new faces), faces with two or more fold edges, area /
start area, AR >= 10, boundary and non-manifold edges, protocol v1 Chamfer / NC / F1@0.01, held-out PSNR (TS+'s
render.py + metrics.py) and PSNR on the object (inside the true silhouette), and the share of the edge length on a
colour boundary (edges projected on the GT surface, as scripts/colour_boundary_check.py measures it), also over the
edges that are not folds. Colour-edge effect = that share on the patch photos minus the control's, per start and method.

Usage (p2m env, CPU):
    python scripts/connectivity_repair_eval.py --root outputs/routeA2 --repaired outputs/connectivity_repair \
        --json outputs/connectivity_repair/summary.json --out docs/results/2026-12-11_connectivity_repair.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from routeA2_report import silhouette_split  # noqa: E402
from tsplus_mesh_eval import NEAR_BOUNDARY, closest_on_gt, edge_samples, patch_boundary  # noqa: E402

from photo2mesh.eval.mesh_stats import aspect_ratio, connectivity, flipped_faces  # noqa: E402
from photo2mesh.eval.protocol import score_mesh, unit_cube_transform  # noqa: E402
from photo2mesh.io import load_mesh  # noqa: E402
from photo2mesh.mesh.connectivity import edge_folds, interior_edges  # noqa: E402

SHAPES = {"patch": "thingi_105924_patch", "control": "thingi_105924"}
STARTS = ("tsdf", "gtref")
ROWS = ("start", "e5nf", "e5nf-flip", "e5nf-bpa", "e5nfF", "e5nfF100", "e5nfFt", "a5")
TRAINED = ("e5nfF", "e5nfF100", "e5nfFt")  # flips during training every 500 / 100 iterations (V fixed at each pass);
                                           # every 500 + in-surface smoothing kappa_t 0.5


def area(v: np.ndarray, f: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def folds_gt(gt: trimesh.Trimesh, v: np.ndarray, f: np.ndarray) -> dict:
    """edge_folds with the GT normal at each interior edge's closest GT point as the axis."""
    e, _, _ = interior_edges(f)
    _, n, _ = closest_on_gt(gt, 0.5 * (v[e[:, 0]] + v[e[:, 1]]))
    return edge_folds(v, f, axis_edge=n)


def on_boundary(gt: trimesh.Trimesh, tree: cKDTree, scale: float, v: np.ndarray, f: np.ndarray, fold: dict) -> dict:
    """Share of the edge length within NEAR_BOUNDARY of a colour boundary, edge samples projected on the GT surface
    (as colour_boundary_check.in_surface), over all edges and over the edges that are not folds."""
    es, w, e, idx = edge_samples(v, f, 0.002 / scale, return_edges=True)
    ps, _, _ = closest_on_gt(gt, es)
    on = tree.query(ps)[0] * scale < NEAR_BOUNDARY
    nv = int(f.max()) + 1
    ke = e[:, 0] * nv + e[:, 1]
    kf = fold["edges"][:, 0] * nv + fold["edges"][:, 1]
    is_fold = np.zeros(len(e), bool)
    is_fold[np.searchsorted(ke, kf[fold["fold"]])] = True
    fl = is_fold[idx]
    return {"on_boundary": float(w[on].sum() / w.sum()),
            "on_boundary_not_fold": float(w[on & ~fl].sum() / w[~fl].sum()) if (~fl).any() else None,
            "edge_length": float(w.sum() * scale)}


def score(gt, tree, scale, v0, f0, v, f, run: Path | None, scene_dir: Path, masks: Path, index_flipped: bool) -> dict:
    sc = score_mesh(trimesh.Trimesh(v, f, process=False), gt)
    fo = folds_gt(gt, v, f)
    c = connectivity(v, f)
    out = {"faces": int(len(f)), "vertices_used": c["V_used"], "vertices": int(len(v)),
           "flipped": float(flipped_faces(v0, v, f).mean()) if index_flipped else None,
           "fold_edges": fo["fold_edge_share"], "faces_two_folds": fo["faces_two_folds_share"],
           "area_over_start": area(v, f) / area(v0, f0), "ar10": float((aspect_ratio(v, f) >= 10).mean()),
           "boundary_edges": c["boundary_edges"], "nonmanifold_edges": c["nonmanifold_edges"],
           "components": c["components"], "CD": float(sc["CD"]), "NC": float(sc["NC"]), "F1": float(sc["F1@0.01"]),
           **on_boundary(gt, tree, scale, v, f, fo)}
    if run is not None:
        res = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else {}
        app = next(iter(res.values()), {})
        out["PSNR"] = app.get("PSNR")
        out["PSNR_fg"] = silhouette_split(run, scene_dir, masks).get("PSNR_fg")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="outputs/routeA2")
    ap.add_argument("--repaired", default="outputs/connectivity_repair")
    ap.add_argument("--trained", default="outputs/routeA2_flip", help="OUTROOT of the e5nfF / e5nfFt runs")
    ap.add_argument("--json", default="outputs/connectivity_repair/summary.json")
    ap.add_argument("--out", default="docs/results/2026-12-11_connectivity_repair.md")
    args = ap.parse_args()
    root, rep = Path(args.root), Path(args.repaired)
    R: dict = {}
    gt = tree = scale = None
    for tex, tok in SHAPES.items():
        masks = Path("data/scenes_heldout") / "thingi_105924" / ("images_patch_masks" if tex == "patch" else "images_tex_masks")
        for s in STARTS:
            run = root / tok / f"{s}_e5nf"
            ev = json.loads((run / "eval.json").read_text())
            if gt is None:
                gt = load_mesh(Path(ev["scene"]) / "gt_normalized.ply")
                scale = unit_cube_transform(gt)[1]
                tree = cKDTree(patch_boundary(gt))
            init = np.load(root / tok / f"init_{s}.npz")
            v0, f0 = init["vertices"].astype(np.float64), init["faces"].astype(np.int64)
            v1 = np.load(run / "tsplus_mesh.npz")["vertices"].astype(np.float64)
            scene_dir = root / tok / "scene"
            rows = {"start": score(gt, tree, scale, v0, f0, v0, f0, None, scene_dir, masks, False),
                    "e5nf": score(gt, tree, scale, v0, f0, v1, f0, run, scene_dir, masks, True)}
            cb = json.loads((run / "colour_boundary.json").read_text())
            rows["e5nf"]["check_on_boundary_colour_boundary_json"] = cb["edge_length_on_boundary_after"]
            for m in ("flip", "bpa"):
                d = rep / tok / f"{s}_e5nf-{m}"
                if (d / "tsplus_mesh.npz").exists():
                    z = np.load(d / "tsplus_mesh.npz")
                    rows[f"e5nf-{m}"] = score(gt, tree, scale, v0, f0, z["vertices"].astype(np.float64),
                                              z["faces"].astype(np.int64), d, scene_dir, masks, False)
                    rows[f"e5nf-{m}"]["repair"] = json.loads((d / "repair.json").read_text())
            for k in TRAINED:
                d = Path(args.trained) / tok / f"{s}_{k}"
                if (d / "tsplus_mesh.npz").exists() and (d / "results.json").exists():
                    z = np.load(d / "tsplus_mesh.npz")
                    rows[k] = score(gt, tree, scale, v0, f0, z["vertices"].astype(np.float64),
                                    z["faces"].astype(np.int64), d, scene_dir, masks, False)
                    tr = json.loads((d / "tsplus_run.json").read_text())
                    rows[k]["flips_total"], rows[k]["flip_passes"] = tr.get("flips_total"), tr.get("flip_passes")
            a5 = root / tok / f"{s}_a5"
            if (a5 / "tsplus_mesh.npz").exists():
                rows["a5"] = score(gt, tree, scale, v0, f0, np.load(a5 / "tsplus_mesh.npz")["vertices"].astype(np.float64),
                                   f0, a5, scene_dir, masks, True)
            R[f"{tex}/{s}"] = rows
            print(f"[connectivity_repair_eval] {tex} {s}: " + "; ".join(
                f"{k} folds {r['fold_edges']:.3f} area x{r['area_over_start']:.2f} CD {r['CD']:.3f} PSNR {r.get('PSNR')}"
                for k, r in rows.items()), flush=True)
    effect = {s: {k: R[f"patch/{s}"][k]["on_boundary"] - R[f"control/{s}"][k]["on_boundary"]
                  for k in ROWS if k in R[f"patch/{s}"] and k in R[f"control/{s}"]} for s in STARTS}
    effect_nf = {s: {k: (R[f"patch/{s}"][k]["on_boundary_not_fold"] or 0) - (R[f"control/{s}"][k]["on_boundary_not_fold"] or 0)
                     for k in ROWS if k in R[f"patch/{s}"] and k in R[f"control/{s}"]} for s in STARTS}
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"runs": R, "effect": effect, "effect_not_fold": effect_nf}, indent=2))
    write_report(Path(args.out), R, effect, effect_nf)


LABELS = {"start": "start mesh", "e5nf": "e5nf as trained (sliding free, no guard)",
          "e5nf-flip": "e5nf, then edge flips (V fixed)", "e5nf-bpa": "e5nf, then ball pivoting (same vertices)",
          "e5nfF": "e5nf + flips every 500 iterations", "e5nfF100": "e5nf + flips every 100 iterations",
          "e5nfFt": "e5nf + flips every 500 + in-surface smoothing", "a5": "a5 (main variant)"}


def compact_table(R: dict, effect: dict, keys: tuple[str, ...] = ("control/tsdf", "control/gtref")) -> list[str]:
    """One row per mesh kind: means over the given runs (default: the procedural-texture control, both starts: the
    runs step 2's geometry rule is defined on); the colour-edge effect per start needs the patch runs too."""
    L = ["| mesh | runs | faces on >= 2 folds % | fold edges % | area / start | AR >= 10 % | Chamfer after / start | "
         "NC | F1@0.01 | held-out PSNR | PSNR on object | colour-edge effect (TSDF / GT) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ROWS:
        rows = [(key, R[key][k]) for key in keys if key in R and k in R[key]]
        if not rows:
            continue
        def m(f):
            x = [f(key, r) for key, r in rows]
            x = [v for v in x if v is not None]
            return float(np.mean(x)) if x else None
        def pf(x, n=1, pct=False):
            return "-" if x is None else (f"{100 * x:.{n}f}" if pct else f"{x:.{n}f}")
        cd = m(lambda key, r: r["CD"] / R[key]["start"]["CD"])
        eff = " / ".join(f"{effect[s][k]:+.3f}" if k in effect.get(s, {}) else "-" for s in STARTS)
        L.append(f"| {LABELS.get(k, k)} | {len(rows)} | {pf(m(lambda key, r: r['faces_two_folds']), 1, True)} | "
                 f"{pf(m(lambda key, r: r['fold_edges']), 1, True)} | {pf(m(lambda key, r: r['area_over_start']), 2)} | "
                 f"{pf(m(lambda key, r: r['ar10']), 1, True)} | {pf(cd, 3)} | {pf(m(lambda key, r: r['NC']), 3)} | "
                 f"{pf(m(lambda key, r: r['F1']), 3)} | {pf(m(lambda key, r: r.get('PSNR')), 2)} | "
                 f"{pf(m(lambda key, r: r.get('PSNR_fg')), 2)} | {eff} |")
    return L


def write_report(out: Path, R: dict, effect: dict, effect_nf: dict) -> None:
    def p(x, n=1, pct=False):
        return "-" if x is None else (f"{100 * x:.{n}f}" if pct else f"{x:.{n}f}")
    L = ["# Connectivity repair of e5nf with the vertices fixed (11 Dec, second plan, item B)", "",
         "Generated by `scripts/connectivity_repair_eval.py` from `scripts/connectivity_repair.py` "
         "(`slurm/connectivity_repair.sbatch`). Shape thingi_105924, v24 rig, 8 held-out views; patch = hard-edged "
         "colour patches in the photos, control = the procedural texture of the same shape.", "",
         "Rows: the start mesh; e5nf as trained (start faces over the moved vertices); e5nf-flip (the same faces after "
         "edge flips: folds first, then the smallest angle); e5nf-bpa (the same vertices triangulated again by ball "
         "pivoting); e5nfF / e5nfF100 (e5nf trained again with edge flips every 500 / 100 iterations, the vertices "
         "fixed at each pass); e5nfFt (every 500, plus in-surface smoothing kappa_t 0.5); a5 for reference. Flipped = faces whose normal reversed against the start (only defined while the "
         "faces are the start's). Fold = an interior edge whose two faces lie on the same side of it along the GT "
         "normal (they overlap). Area / start = surface area over the start mesh's. On boundary = share of the edge "
         "length within 0.5% of a colour boundary after projection on the GT surface (as colour_boundary_check).", ""]
    hdr = ("| shape | start | mesh | faces | vertices used | flipped % | fold edges % | faces on >= 2 folds % | area / start | "
           "AR >= 10 % | boundary edges | non-manifold edges | Chamfer | NC | F1@0.01 | held-out PSNR | PSNR on object | "
           "on boundary | on boundary, no folds |")
    L += [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    for key, rows in R.items():
        tex, s = key.split("/")
        for k in ROWS:
            if k not in rows:
                continue
            r = rows[k]
            L.append(f"| {tex} | {s} | {k} | {r['faces']:,} | {r['vertices_used']:,} / {r['vertices']:,} | "
                     f"{p(r['flipped'], 1, True)} | {p(r['fold_edges'], 1, True)} | {p(r['faces_two_folds'], 1, True)} | "
                     f"{r['area_over_start']:.2f} | {p(r['ar10'], 1, True)} | {r['boundary_edges']:,} | "
                     f"{r['nonmanifold_edges']:,} | {r['CD']:.3f} | {r['NC']:.3f} | {r['F1']:.3f} | {p(r.get('PSNR'), 2)} | "
                     f"{p(r.get('PSNR_fg'), 2)} | {r['on_boundary']:.3f} | {p(r['on_boundary_not_fold'], 3)} |")
    L += ["", "Means over the procedural-texture runs (control, both starts: the runs of step 2's geometry rule); Chamfer "
          "as after / start; colour-edge effect per start (TSDF / GT, patch minus control):", ""] + compact_table(R, effect)
    L += ["", "Colour-edge effect (on-boundary share, patch minus control; all edges / edges that are not folds):", "",
          "| start | " + " | ".join(ROWS) + " |", "|---|" + "---|" * len(ROWS)]
    for s in STARTS:
        L.append(f"| {s} | " + " | ".join(
            f"{effect[s][k]:+.3f} / {effect_nf[s][k]:+.3f}" if k in effect[s] else "-" for k in ROWS) + " |")
    if out.exists():                                   # a hand-written reading (<!-- interp --> block) survives a rerun
        keep = re.search(r"<!-- interp -->.*?<!-- /interp -->", out.read_text(), re.S)
        if keep:
            L[4:4] = [keep.group(0), ""]
    out.write_text("\n".join(L) + "\n")
    print(f"[connectivity_repair_eval] wrote {out}")


if __name__ == "__main__":
    main()
