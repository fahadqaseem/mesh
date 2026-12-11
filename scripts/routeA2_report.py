"""Route A again (10 Dec plan, step 2): tables, held-out PSNR over iterations and the before/after figure of the best
variant, from the runs of slurm/routeA2.sbatch.

Usage (p2m env, CPU, a few minutes with figures):
    python scripts/routeA2_report.py --root outputs/routeA2 --rig v24 [--tokens "105924 697228 77949 105924p"] \
        [--variants "E1 E2 ..."] [--out docs/results/2026-12-10_routeA2.md] [--no-figures]
Reads <root>/<shape>[_patch]/{init_<start>.npz, <start>_<variant>/{eval.json, tsplus_run.json, TS+ test renders}}.
Writes the report (the hand-written summary between <!-- interp --> and <!-- /interp --> is kept),
outputs/routeA2_summary.json, docs/results/figures/2026-12-10_routeA2_curves.png and ..._before_after.jpg.

Best variant, rule fixed before the runs: among the variants that move vertices, those whose mean flipped-face share
is below 5% and whose mean Chamfer after / before is at most 1.05 (6 runs: 3 shapes x 2 starts, procedural texture);
of those, the highest mean held-out PSNR.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from photo2mesh.eval.protocol import unit_cube_transform
from photo2mesh.io import load_mesh
from photo2mesh.viz import render_mesh

sys.path.insert(0, str(Path(__file__).parent))
from tsplus_report import (f2, motion, noise_reference, render_dir, render_dir_ok, test_view, tri_area,  # noqa: E402
                           vertex_normals, view_psnr, zoom_camera, zoom_window)

DATE = "2026-12-10"
STARTS = {"tsdf": "TSDF cloud (pipeline)", "gtref": "clean GT points (reference)"}
VARIANTS = {   # name: (label, family, line style)
    "E1": ("E1: vertices frozen", "E1", "-"),
    "E1bg": ("E1 + random background (vertices frozen)", "E1", "--"),
    "E2": ("E2: vertices move (TS+ default)", "E2", "-"),
    "E2bg": ("E2 + random background", "E2bg", "-"),
    "E2bgslow": ("+ vertex lr x0.1, frozen until 5k", "E2bgslow", "-"),
    "a05": ("(a) Laplacian of V - V0, kappa 0.05", "a", "-"),
    "a5": ("(a) Laplacian of V - V0, kappa 0.5", "a", "--"),
    "b": ("(b) normal-only motion", "b", "-"),
    "c05": ("(c) umbrella Laplacian of V, kappa 0.05", "c", "-"),
    "c5": ("(c) umbrella Laplacian of V, kappa 0.5", "c", "--"),
    "ls3e2": ("(d) Large Steps, lr 3e-2 (paper)", "ls", "-"),
    "ls3e3": ("(d) Large Steps, lr 3e-3", "ls", "--"),
    # 11 Dec plan, item 3: (e) the (a) penalty on the normal part of V - V0 only, plus a fold guard (faces past 90
    # degrees from their start normal pushed back); on E2bg (full vertex lr from 1k) unless marked slow
    "e5": ("(e) normal-part Laplacian, kappa 0.5, fold guard", "e", "-"),
    "e05": ("(e) normal-part Laplacian, kappa 0.05, fold guard", "e", ":"),
    "e5slow": ("(e) kappa 0.5, fold guard, on E2bgslow", "e", "--"),
    "e5g60": ("(e) kappa 0.5, fold guard from 60 degrees", "e", "-."),
    "e5nf": ("(e) kappa 0.5, no fold guard", "e", (0, (1, 3))),
    "E2bgfg": ("E2 + random background + fold guard only", "E2bg", "--"),
}
FROZEN = ("E1", "E1bg")       # baselines: no vertex motion


def frozen_base(v: str) -> str:
    """The frozen run with the same background as variant v (E1 for E1 and E2, E1bg for the random-background ones)."""
    return "E1" if v in ("E1", "E2") else "E1bg"


# reference categorical palette of the dataviz method, light surface, fixed order; one colour per family
FAMILY_COLOUR = {"E1": "#257de0", "E2": "#f47230", "E2bg": "#00b894", "E2bgslow": "#f2a600", "a": "#ee7fac",
                 "b": "#008a17", "c": "#6a4ce2", "ls": "#ec4647",
                 "e": "#008a17"}   # (e) shares (b)'s green: both normal-only ideas, never in the same report


def token_dir(root: Path, tok: str) -> tuple[str, Path, bool]:
    """(shape, folder, patch texture?) of a shape token such as 105924 or 105924p."""
    if tok.endswith("+proc"):                        # step 3 control: the ShapeNet object with the procedural texture
        return tok[:-5], root / f"{tok[:-5]}_proc", False
    if "_" in tok:                                   # a scene name, e.g. shapenet_<synset>_<id> (step 3)
        return tok, root / tok, False
    s = f"thingi_{tok.rstrip('p')}"
    patch = tok.endswith("p")
    return s, root / (f"{s}_patch" if patch else s), patch


def silhouette_split(run: Path, scene: Path, masks: Path) -> dict:
    """Held-out error inside and outside the true silhouette, from TS+'s saved test renders (latest ours_<it>) and the
    alpha masks of the held-out renders (> 0.5 = object): the share of the squared error that falls on true background,
    PSNR over the object's pixels only, and the share of true-background pixels the render paints non-white (any
    channel below 0.9). With the faces fixed, leftover triangles outside the object cannot be pruned; a white training
    background lets them turn white, a random one does not."""
    outs = sorted(run.glob("test/ours_*"), key=lambda q: int(q.name.split("_")[-1]))
    tf = scene / "transforms_test.json"
    if not outs or not tf.exists() or not masks.exists():
        return {}
    d = outs[-1]
    rgb = lambda q: np.asarray(Image.open(q).convert("RGB"), np.float64) / 255.0
    err_in = err_out = 0.0
    psnr_fg, painted = [], []
    for k, fr in enumerate(json.loads(tf.read_text())["frames"]):
        r, g = rgb(d / "renders" / f"{k:05d}.png"), rgb(d / "gt" / f"{k:05d}.png")
        idx = int(re.search(r"(\d+)$", Path(fr["file_path"]).name).group(1))
        m = Image.open(masks / f"mask_{idx:03d}.png").convert("L")
        if m.size != (r.shape[1], r.shape[0]):
            m = m.resize((r.shape[1], r.shape[0]), Image.BILINEAR)
        fg = np.asarray(m, np.float64) / 255.0 > 0.5
        se = ((r - g) ** 2).mean(-1)
        err_in, err_out = err_in + se[fg].sum(), err_out + se[~fg].sum()
        psnr_fg.append(-10 * np.log10(max(se[fg].mean(), 1e-12)))
        painted.append(float((r[~fg] < 0.9).any(-1).mean()))
    return {"err_out_share": err_out / max(err_in + err_out, 1e-12), "PSNR_fg": float(np.mean(psnr_fg)),
            "bg_painted": float(np.mean(painted))}


SHARED_MIB = 2200     # median GPU memory in use above this = the run shared its GPU for most of its training, so its
                      # time is not that of a run alone (median alone 1.1-1.8 GB; each other run adds 1.2-1.7 GB;
                      # slurm/routeA2_packed.sbatch and routeA2_queue.sbatch run 4 at once)


def gpu_shared(run: Path) -> bool | None:
    """Did the run share its GPU with other runs? From its 1 Hz nvidia-smi trace (memory.used of the whole GPU)."""
    f = run / "gpu_mem_mib.txt"
    mib = [float(x) for x in f.read_text().split() if x.replace(".", "", 1).isdigit()] if f.exists() else []
    return float(np.median(mib)) > SHARED_MIB if mib else None


def ar10(hist: dict) -> float:
    """Share of triangles with aspect ratio >= 10 (last bin of photo2mesh.eval.mesh_stats.AR_BINS)."""
    return float(list(hist.values())[-1])


def load(root: Path, tokens: list[str], variants: list[str]) -> dict:
    R = {}
    for tok in tokens:
        s, d, patch = token_dir(root, tok)
        if not d.exists():
            continue
        masks = Path("data/scenes_heldout") / s / ("images_patch_masks" if patch else
                                                   "images_proc_masks" if tok.endswith("+proc") else "images_tex_masks")
        g, gt_area = None, None                                       # GT mesh, read once per shape
        for inp in STARTS:
            for v in variants:
                run = d / f"{inp}_{v}"
                if not (run / "eval.json").exists():
                    continue
                ev = json.loads((run / "eval.json").read_text())
                tr = json.loads((run / "tsplus_run.json").read_text())
                if g is None:
                    g = load_mesh(Path(ev["scene"]) / "gt_normalized.ply")
                    gt_area = float(tri_area(np.asarray(g.vertices, np.float64), np.asarray(g.faces)).sum())
                m = motion(d / f"init_{inp}.npz", run, ev, gt_area) or {}
                if m and v not in FROZEN and tr.get("smooth") != "largesteps":
                    ref = noise_reference(tr["lr_triangles_points_init"], tr["iterations"], start=tr["vertices_move_from"],
                                          dims=1 if tr.get("smooth") == "normal_only" else 3)
                    m["noise_reference_mean"], m["disp_mean_over_noise_reference"] = ref, m["disp_mean"] / ref
                elif m:
                    m["noise_reference_mean"] = m["disp_mean_over_noise_reference"] = None
                curve = tr.get("curve") or []
                peak = max(curve, key=lambda r: r["test_psnr"]) if curve else {}
                R[(tok, inp, v)] = {
                    "PSNR": ev.get("PSNR"), "SSIM": ev.get("SSIM"), "LPIPS": ev.get("LPIPS"),
                    "CD_before": ev["before"]["CD"], "CD_after": ev["after"]["CD"],
                    "CD_ratio": ev["after"]["CD"] / ev["before"]["CD"],
                    "F1_before": ev["before"]["F1@0.01"], "F1_after": ev["after"]["F1@0.01"],
                    "NC_before": ev["before"]["NC"], "NC_after": ev["after"]["NC"],
                    "HD_after": ev["after"]["HD"], "P_after": ev["after"]["P@0.01"], "R_after": ev["after"]["R@0.01"],
                    "flipped": ev["flipped_share"], "ar10_before": ar10(ev["ar_hist_before"]),
                    "ar10_after": ar10(ev["ar_hist_after"]), "disp_mean": ev["disp_mean"], "disp_p95": ev["disp_p95"],
                    "area_over_start": (m["area_e2"] / m["area_start"]) if m else 1.0,
                    "area_over_gt": m.get("area_e2_over_gt") if m else None,
                    "neighbour_cos": m.get("neighbour_cos") if m else None,
                    "disp_over_noise": m.get("disp_mean_over_noise_reference") if m else None,
                    "train_min": tr["train_s"] / 60, "gpu_gib": tr["gpu_peak_reserved_gib"],
                    "gpu_shared": gpu_shared(run),
                    "train_min_alone": tr["train_s"] / 60 if gpu_shared(run) is False else None,
                    "smooth_lambda": tr.get("smooth_lambda"), "grad_rms_calib": tr.get("grad_rms_calib"),
                    "edge_median": tr.get("edge_median"), "psnr_peak": peak.get("test_psnr"),
                    "psnr_peak_iter": peak.get("iteration"), "curve": curve,
                    "geo_curve": ev.get("geometry_curve") or [],
                    "colour_boundary": ev.get("colour_boundary"), "where": ev.get("where"),
                    "cb_in": json.loads((run / "colour_boundary.json").read_text())
                    if (run / "colour_boundary.json").exists() else None,
                    "V": ev["connectivity"]["V"], "T": ev["connectivity"]["T"], "scene": ev["scene"],
                    **silhouette_split(run, d / "scene", masks)}
    for (tok, inp, v), r in R.items():                               # paired: same shape, start and background
        b = R.get((tok, inp, frozen_base(v)))
        r["PSNR_gain"] = (r["PSNR"] - b["PSNR"]) if b and r["PSNR"] is not None and b["PSNR"] is not None else None
    return R


def mean(rows: list[dict], k: str) -> float | None:
    x = [r[k] for r in rows if r.get(k) is not None]
    return float(np.mean(x)) if x else None


def best_variant(R: dict, tokens: list[str], variants: list[str]) -> tuple[str | None, list[str]]:
    """The rule of the module docstring, on the procedural-texture shapes; also the valid variants."""
    proc = [t for t in tokens if not (t.endswith("p") and "_" not in t)]
    valid, best, best_psnr = [], None, -np.inf
    for v in variants:
        if v in FROZEN:
            continue
        rows = [R[(t, i, v)] for t in proc for i in STARTS if (t, i, v) in R]
        if len(rows) < 2 * len(proc):
            continue
        if mean(rows, "flipped") < 0.05 and mean(rows, "CD_ratio") <= 1.05:
            valid.append(v)
            psnr = mean(rows, "PSNR")                                 # None if TS+'s metrics.py failed everywhere
            if psnr is not None and psnr > best_psnr:
                best, best_psnr = v, psnr
    return best, valid


def tables(R: dict, tokens: list[str], variants: list[str]) -> list[str]:
    proc = [t for t in tokens if not (t.endswith("p") and "_" not in t)]
    patch = [t for t in tokens if t.endswith("p") and "_" not in t]
    L = []
    hdr = ("| variant | n | held-out PSNR | gain over frozen | PSNR on the object | error outside the object % | SSIM | "
           "LPIPS | Chamfer after / before | F1@0.01 after | "
           "NC after | flipped faces % | AR >= 10 % | area / start | vertex move (% of size) | move / noise ref. | "
           "neighbour cos | train min (GPU alone) |")
    sep = "|---|" + "---|" * 17

    def row(v: str, rows: list[dict]) -> str:
        p = lambda k, d=2, s=1.0: "-" if mean(rows, k) is None else f"{mean(rows, k) * s:.{d}f}"
        return (f"| {VARIANTS[v][0]} | {len(rows)} | {p('PSNR')} | {p('PSNR_gain')} | {p('PSNR_fg')} | "
                f"{p('err_out_share', 0, 100)} | {p('SSIM', 3)} | {p('LPIPS', 3)} | "
                f"{p('CD_ratio', 3)} | "
                f"{p('F1_after', 3)} | {p('NC_after', 3)} | {p('flipped', 1, 100)} | {p('ar10_after', 1, 100)} | "
                f"{p('area_over_start')} | {p('disp_mean', 2)} | {p('disp_over_noise')} | {p('neighbour_cos')} | "
                f"{p('train_min_alone', 1)} |")

    L += [f"### All variants: mean over {len(proc)} shapes x 2 start meshes (procedural texture)", "",
          "Held-out = the 8 views of `data/scenes_heldout` (no run trains on them), TS+'s own render.py + metrics.py. "
          "Chamfer (protocol v1, x100 frame) of the mesh after training over the start mesh's: below 1 = closer to the "
          "true surface. Gain over frozen = held-out PSNR minus that of the frozen run with the same shape, start and "
          "background (E1 for E2, E1 + random background for the others), paired per run: what moving the vertices "
          "adds. PSNR on the object = over the pixels inside the true silhouette only (alpha masks of the held-out "
          "renders); error outside the object = share of the held-out squared error on true background, where leftover "
          "triangles show (faces are fixed, so they cannot be pruned; with a white training background they can turn "
          "white, with a random one they cannot). Flipped = faces whose normal reversed against the start. Area / start = surface area after "
          "over before (folds and fly-away triangles add area). Move / noise ref. = mean vertex move over the mean move "
          "of a pure Adam random walk at that variant's learning rate (1 = indistinguishable from noise). Neighbour "
          "cos = mean cosine between the moves of the two ends of each edge (0 = unrelated, 1 = rigid).", "", hdr, sep]
    for v in variants:
        rows = [R[(t, i, v)] for t in proc for i in STARTS if (t, i, v) in R]
        if rows:
            L.append(row(v, rows))
    for inp in STARTS:
        L += ["", f"### Start mesh from the {STARTS[inp]}: mean over {len(proc)} shapes", "", hdr, sep]
        for v in variants:
            rows = [R[(t, inp, v)] for t in proc if (t, inp, v) in R]
            if rows:
                L.append(row(v, rows))
    if patch:
        L += ["", "### Hard-edged colour patches (" + ", ".join(f"thingi_{t.rstrip('p')}" for t in patch) +
              "): do mesh edges move onto the colour boundaries?", "",
              "Colour boundaries = where the patch colour changes on the GT surface (Voronoi bisectors, exact). The "
              "boundaries lie on the GT surface, so a vertex that only moves towards the surface also gets closer to "
              "them; every vertex and edge sample is therefore projected onto the GT surface first "
              "(`scripts/colour_boundary_check.py`), so only motion along the surface counts. Control = the same shape "
              "with the procedural texture (no colour edges in its photos; same boundary curves, same variant; the GT-points "
              "start mesh is the same mesh in both, the TSDF start comes from each texture's own pipeline run). "
              "On boundary = share of the mesh's edge length within 0.5% of a boundary (the area of that band: about "
              "5%). Closer = share of the vertices near a boundary (< 2%) that slid along the surface (> 0.1%) and ended "
              "nearer to it: chance is below 0.5, because random moves away from a curve lengthen the distance more "
              "often than they shorten it. After, unflipped edges = the on-boundary share over the edges that no "
              "flipped face touches, so edge length piled onto a boundary by folding does not count. Edge length / "
              "start = total edge length after over before (folds add length). The patch effect is patch minus "
              "control.", "",
              "| variant | start | photos | PSNR | Chamfer after / before | flipped % | on boundary before | after | "
              "after, unflipped edges | edge length / start | closer | vertices near a boundary that slid |",
              "|---|---|---|" + "---|" * 9]
        effects = {}
        for t in patch:
            base = t.rstrip("p")
            for v in variants:
                for inp in STARTS:
                    for tok, label in ((t, "patches"), (base, "procedural (control)")):
                        r = R.get((tok, inp, v))
                        if not r:
                            continue
                        cb = r.get("cb_in") or {}
                        grow = (cb["edge_length_after"] / cb["edge_length_before"]
                                if cb.get("edge_length_after") and cb.get("edge_length_before") else None)
                        L.append(f"| {VARIANTS[v][0]} | {inp} | {label} | {f2(r['PSNR'])} | {r['CD_ratio']:.3f} | "
                                 f"{100 * r['flipped']:.1f} | {f2(cb.get('edge_length_on_boundary_before'), 3)} | "
                                 f"{f2(cb.get('edge_length_on_boundary_after'), 3)} | "
                                 f"{f2(cb.get('edge_length_on_boundary_after_unflipped'), 3)} | {f2(grow, 2)} | "
                                 f"{f2(cb.get('closer_share'), 2)} | "
                                 f"{cb.get('near_slid_vertices', '-')} of {cb.get('near_vertices', '-')} |")
                    a, c = (R.get((t, inp, v)) or {}).get("cb_in"), (R.get((base, inp, v)) or {}).get("cb_in")
                    if a and c and a.get("closer_share") is not None and c.get("closer_share") is not None:
                        d_on = ((a["edge_length_on_boundary_after"] - a["edge_length_on_boundary_before"])
                                - (c["edge_length_on_boundary_after"] - c["edge_length_on_boundary_before"]))
                        au, cu = a.get("edge_length_on_boundary_after_unflipped"), c.get("edge_length_on_boundary_after_unflipped")
                        d_un = ((au - a["edge_length_on_boundary_before"]) - (cu - c["edge_length_on_boundary_before"])
                                if au is not None and cu is not None else None)
                        effects.setdefault(v, []).append((inp, d_on, d_un, a["closer_share"] - c["closer_share"]))
        if effects:
            L += ["", "Patch effect (patch minus control) per variant: change of the on-boundary share (all edges, and "
                  "only the edges no flipped face touches), and of the closer share; positive = edges and vertices moved "
                  "onto the colour boundaries more than without colour edges.",
                  "", "| variant | start | on-boundary change, patch minus control | same, unflipped edges only | "
                  "closer, patch minus control |", "|---|---|---|---|---|"]
            for v, rows in effects.items():
                for inp, d_on, d_un, d_cl in rows:
                    L.append(f"| {VARIANTS[v][0]} | {inp} | {d_on:+.3f} | {'-' if d_un is None else f'{d_un:+.3f}'} | "
                             f"{d_cl:+.2f} |")
    L += ["", "### Chamfer during training: start, lowest, and at the end (mean over the procedural runs)", "",
          "From the vertices saved every 500 iterations (protocol v1, as before / after). The lowest point is what a "
          "stop at the right iteration would give; it needs a stopping rule that does not see the GT. Never below the "
          "start = runs whose Chamfer never went below the start mesh's (their lowest is the start); the iteration of the "
          "lowest is the median over the other runs.", "",
          "| variant | at start | lowest | never below the start | iteration of lowest (median) | F1@0.01 there | "
          "end (30k) | held-out PSNR there |",
          "|---|---|---|---|---|---|---|---|"]
    for v in variants:
        rows = [R[(t, i, v)] for t in proc for i in STARTS if (t, i, v) in R and R[(t, i, v)]["geo_curve"]]
        if not rows:
            continue
        lows = [min(r["geo_curve"], key=lambda g: g["CD"]) for r in rows]     # first minimum: the start if never below
        at = [next((c["test_psnr"] for c in r["curve"] if c["iteration"] == lo["iteration"]), None)
              for r, lo in zip(rows, lows)]
        at = [x for x in at if x is not None]
        below = [lo["iteration"] for lo in lows if lo["iteration"] > 0]
        L.append(f"| {VARIANTS[v][0]} | {np.mean([r['geo_curve'][0]['CD'] for r in rows]):.3f} | "
                 f"{np.mean([lo['CD'] for lo in lows]):.3f} | {len(rows) - len(below)} of {len(rows)} | "
                 f"{int(np.median(below)) if below else '-'} | "
                 f"{np.mean([lo['F1@0.01'] for lo in lows]):.3f} | {np.mean([r['geo_curve'][-1]['CD'] for r in rows]):.3f} | "
                 f"{f2(float(np.mean(at)) if at else None)} |")
    L += ["", "### Held-out PSNR: peak during training and at the end (mean over the procedural runs)", "",
          "| variant | at start | peak | iteration of peak (median) | end (30k) |", "|---|---|---|---|---|"]
    for v in variants:
        rows = [R[(t, i, v)] for t in proc for i in STARTS if (t, i, v) in R and R[(t, i, v)]["curve"]]
        if rows:
            L.append(f"| {VARIANTS[v][0]} | {np.mean([r['curve'][0]['test_psnr'] for r in rows]):.2f} | "
                     f"{np.mean([r['psnr_peak'] for r in rows]):.2f} | {int(np.median([r['psnr_peak_iter'] for r in rows]))} | "
                     f"{np.mean([r['curve'][-1]['test_psnr'] for r in rows]):.2f} |")
    cal = [(t, i, v, R[(t, i, v)]) for t in tokens for i in STARTS for v in variants
           if (t, i, v) in R and R[(t, i, v)]["smooth_lambda"] is not None]
    if cal:
        L += ["", "### Smoothing weight of (a) and (c): lambda = g_rms / (kappa x median edge)", "",
              "| run | kappa | g_rms (photometric vertex gradient, 500 its before the vertices move) | median edge | lambda |",
              "|---|---|---|---|---|"]
        for t, i, v, r in cal:
            L.append(f"| {token_dir(Path('.'), t)[0]}{'p' if t.endswith('p') else ''} {i} {v} | "
                     f"{0.05 if v.endswith('05') else 0.5} | {r['grad_rms_calib']:.3e} | {r['edge_median']:.4f} | {r['smooth_lambda']:.4g} |")
    L += ["", "### Every run", "",
          "| shape | start | variant | V / T | PSNR | SSIM | LPIPS | Chamfer before -> after | F1@0.01 after | flipped % | "
          "area / start | train min |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if any(r.get("gpu_shared") for r in R.values()):
        L[-2:-2] = ["Train min with * : the run shared its GPU with other runs, up to 4 at once (`slurm/routeA2_packed.sbatch`, "
                    "`slurm/routeA2_queue.sbatch`, when only one GPU was free), which makes training up to 2.5x slower; "
                    "the per-variant tables average only the runs that had a GPU (L40S or H200) to themselves. Scores "
                    "do not depend on it.", ""]
    for t in tokens:
        for i in STARTS:
            for v in variants:
                r = R.get((t, i, v))
                if r:
                    L.append(f"| {token_dir(Path('.'), t)[0]}{' (patches)' if t.endswith('p') else ''} | {i} | {v} | "
                             f"{r['V']:,} / {r['T']:,} | {f2(r['PSNR'])} | {f2(r['SSIM'], 3)} | {f2(r['LPIPS'], 3)} | "
                             f"{r['CD_before']:.3f} -> {r['CD_after']:.3f} | {r['F1_after']:.3f} | {100 * r['flipped']:.1f} | "
                             f"{r['area_over_start']:.2f} | {r['train_min']:.1f}{' *' if r.get('gpu_shared') else ''} |")
    return L


def curves_figure(R: dict, tokens: list[str], variants: list[str], out: Path) -> None:
    """Held-out PSNR, flipped faces and vertex move over the iterations, mean over the procedural runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    proc = [t for t in tokens if not (t.endswith("p") and "_" not in t)]

    def mean_curve(v: str, key: str) -> tuple[np.ndarray, np.ndarray] | None:
        src = "geo_curve" if key == "CD" else "curve"
        cs = [R[(t, i, v)][src] for t in proc for i in STARTS if (t, i, v) in R and R[(t, i, v)][src]]
        if not cs:
            return None
        n = min(len(c) for c in cs)
        return np.array([cs[0][k]["iteration"] for k in range(n)]), np.mean([[c[k][key] for k in range(n)] for c in cs], 0)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 12.6))
    ladder = ["E1", "E1bg", "E2", "E2bg", "E2bgslow"]
    smooth = ["E1bg", "E2bgslow", "a05", "a5", "b", "c05", "c5", "ls3e2", "ls3e3",
              "e5", "e05", "e5slow", "e5g60", "e5nf", "E2bgfg"]
    panels = [(axes[0, 0], "test_psnr", ladder, "Held-out PSNR (dB): the ladder"),
              (axes[0, 1], "test_psnr", smooth, "Held-out PSNR (dB): smoothing options on E2bgslow"),
              (axes[1, 0], "CD", ladder, "Chamfer x100 (protocol v1; lower is better): the ladder"),
              (axes[1, 1], "CD", smooth, "Chamfer x100 (protocol v1; lower is better): smoothing options"),
              (axes[2, 0], "flipped_frac", [v for v in variants if v not in FROZEN],
               "Faces flipped against the start (share)"),
              (axes[2, 1], "disp_mean", [v for v in variants if v not in FROZEN], "Mean vertex move (scene units)")]
    handles = {}                                     # one legend for the figure: a variant has one colour everywhere
    for ax, key, vs, title in panels:
        for v in vs:
            if v not in variants:
                continue
            c = mean_curve(v, key)
            if c is None:
                continue
            lab, fam, ls = VARIANTS[v]
            handles.setdefault(v, ax.plot(c[0] / 1000, c[1], color=FAMILY_COLOUR[fam], ls=ls, lw=1.6, label=lab)[0])
        ax.set_title(title, loc="left", fontsize=10, color="#191919")
        ax.set_xlabel("iteration (thousands)")
        ax.grid(color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    order = [v for v in variants if v in handles]
    fig.legend([handles[v] for v in order], [VARIANTS[v][0] for v in order], loc="lower center", ncol=4,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Route A variants, mean over {len(proc)} shape{'s' if len(proc) != 1 else ''} x 2 start meshes "
                 "(procedural texture); vertices start moving at 1k (E2, E2bg) or 5k (the others)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.065, 1, 0.96))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def before_after(root: Path, R: dict, tokens: list[str], best: str, out: Path, inp: str = "tsdf",
                 label: str = "best variant by the fixed rule", tag: str = "best") -> None:
    """Per shape two rows: full object and a zoom (window of the largest in-surface move of the best variant).
    Columns: start mesh | E2 (left out if not run) | best variant (flat-shaded, edges drawn) | held-out photo | frozen
    render (same background as the best variant: E1 or E1bg) | best render. label names the variant in the title,
    tag in the column captions ("best" unless the figure shows another variant, `--figure-label`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    base = frozen_base(best)
    # TS+ default motion for contrast (E2bg in tests); no such column if neither ran (step 3: E1, E1bg and the best)
    cmp = next((c for c in ("E2", "E2bg") if c != best and any((t, inp, c) in R for t in tokens)), None)
    movers = [cmp, best] if cmp else [best]
    rows = [t for t in tokens if all((t, inp, v) in R for v in [base] + movers)]
    if not rows:
        print(f"[routeA2_report] before / after skipped: no shape has {', '.join([base] + movers)} runs")
        return
    nm = len(movers) + 1                                                    # mesh columns; then photo and 2 renders
    fig, axes = plt.subplots(2 * len(rows), nm + 3, figsize=(17.5 * (nm + 3) / 6, 6.1 * len(rows)))
    axes = np.atleast_2d(axes)
    size, zs = 1036, 560
    for r, tok in enumerate(rows):
        s, d, patch = token_dir(root, tok)
        scene_dir = d / "scene"
        runs = {v: d / f"{inp}_{v}" for v in [base] + movers}
        k, name = test_view(scene_dir, runs[best])
        c2w = np.array(json.loads((scene_dir / "transforms_test.json").read_text())["frames"][k]["transform_matrix"])
        _, scale = unit_cube_transform(load_mesh(Path(R[(tok, inp, best)]["scene"]) / "gt_normalized.ply"))
        a = np.load(d / f"init_{inp}.npz")
        v0, f = a["vertices"].astype(np.float64), a["faces"]
        vs = {v: np.load(runs[v] / "tsplus_mesh.npz")["vertices"].astype(np.float64) for v in movers}
        dd = vs[best] - v0
        n0 = vertex_normals(v0, f)
        tang = np.linalg.norm(dd - (dd * n0).sum(1, keepdims=True) * n0, axis=1)
        wires = [render_mesh(v, f, c2w, size, wire=True) for v in [v0] + [vs[m] for m in movers]]
        img = lambda p: np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)) / 255.0
        photo = img(scene_dir / "test" / f"{name}.png")
        rend = lambda run: img(render_dir(run) / f"{k:05d}.png") if render_dir_ok(run) else np.ones((size, size, 3))
        r1, rb = rend(runs[base]), rend(runs[best])
        fg = np.any([(im < 0.98).any(2) for im in (wires[0], photo)], 0)
        ys, xs = np.nonzero(fg)
        h = int(max(np.ptp(ys), np.ptp(xs)) / 2 * 1.06) + 6
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        zh = max(int(0.22 * h), 24)
        zx, zy = zoom_window(v0, f, tang, c2w, size, zh)
        zc, zfov = zoom_camera(c2w, size, zx, zy, zh)
        zooms = [render_mesh(v, f, zc, zs, yfov_deg=zfov, wire=True) for v in [v0] + [vs[m] for m in movers]]
        e = {v: R[(tok, inp, v)] for v in [base] + movers}
        lab = f"{s}{' (colour patches)' if patch else ''}"
        full = [(wires[0], f"{lab}\nMeshFlow start: {len(v0):,} V, {len(f):,} T; Chamfer {e[best]['CD_before']:.2f}")]
        if cmp:
            full.append((wires[1], f"{VARIANTS[cmp][0]}\nChamfer {e[cmp]['CD_after']:.2f}; flipped "
                                   f"{100 * e[cmp]['flipped']:.1f}%; area x{e[cmp]['area_over_start']:.1f}"))
        full += [(wires[-1], f"{tag}: {VARIANTS[best][0]}\nChamfer {e[best]['CD_after']:.2f}; flipped {100 * e[best]['flipped']:.1f}%; "
                           f"area x{e[best]['area_over_start']:.2f}"),
                (photo, f"held-out photo {name}\n(not used in training)"),
                (r1, f"{VARIANTS[base][0]}\nPSNR view {f2(view_psnr(runs[base], k))}, 8-view {f2(e[base]['PSNR'])}"),
                (rb, f"{tag} render\nPSNR view {f2(view_psnr(runs[best], k))}, 8-view {f2(e[best]['PSNR'])}")]
        for c, (im, title) in enumerate(full):
            ax = axes[2 * r, c]
            ax.imshow(im)
            ax.set_xlim(cx - h, cx + h)
            ax.set_ylim(cy + h, cy - h)
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_axis_off()
            if c in (0, nm):                                              # start mesh and held-out photo
                ax.add_patch(Rectangle((zx - zh, zy - zh), 2 * zh, 2 * zh, fill=False, ec="#ec4647", lw=1.2))
        zp = ([(zooms[0], "zoom: start")] + ([(zooms[1], f"zoom: {cmp}")] if cmp else []) +
              [(zooms[-1], f"zoom: {tag}"), (photo, "zoom: held-out photo"), (r1, "zoom: frozen render"),
               (rb, f"zoom: {tag} render")])
        for c, (im, title) in enumerate(zp):
            ax = axes[2 * r + 1, c]
            ax.imshow(im)
            if c >= nm:
                ax.set_xlim(zx - zh, zx + zh)
                ax.set_ylim(zy + zh, zy - zh)
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_axis_off()
    fig.suptitle(f"Route A before / after, start mesh from the {STARTS[inp]}; {label}: "
                 f"{VARIANTS[best][0]}. Red box: the zoom (largest in-surface move of the {tag} variant).",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.6)
    fig.savefig(out, dpi=100, pil_kwargs={"quality": 88})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/routeA2")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--tokens", default="105924 697228 77949 105924p")
    ap.add_argument("--variants", default=" ".join(VARIANTS))
    ap.add_argument("--name", default="routeA2", help="file stem of the report, figures and summary")
    ap.add_argument("--date", default=DATE, help="date in the report's title and file names")
    ap.add_argument("--title", default="", help="report title (default: Route A again: variants on the <rig> rig)")
    ap.add_argument("--out", default="", help="default docs/results/<date>_<name>.md")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figdir", default="docs/results/figures")
    ap.add_argument("--summary", default="", help="default outputs/<name>_summary.json")
    ap.add_argument("--figure-label", default="", help="with --best: how the figure names that variant "
                    "(default: best variant of step 2), e.g. a runner-up")
    ap.add_argument("--best", default="", help="variant of the before/after figure instead of this report's rule "
                    "(step 3: the best variant of step 2)")
    args = ap.parse_args()
    args.out = args.out or f"docs/results/{args.date}_{args.name}.md"
    args.summary = args.summary or f"outputs/{args.name}_summary.json"
    root, tokens, variants = Path(args.root), args.tokens.split(), args.variants.split()
    R = load(root, tokens, variants)
    best, valid = best_variant(R, tokens, variants)
    n_exp = len(tokens) * 2 * len(variants)
    print(f"[routeA2_report] {len(R)} of {n_exp} runs; valid {valid}; best {best}")
    figs = Path(args.figdir)
    figs.mkdir(parents=True, exist_ok=True)
    L = [f"# {args.title or f'Route A again: variants on the {args.rig} rig'} ({args.date})", "", "<!-- interp -->", "<!-- /interp -->", "",
         "## Set-up", "",
         f"Triangle Splatting+ started from the MeshFlow mesh, faces fixed (as in `{DATE}_routeA_tsplus.md`), now on the "
         f"{args.rig} rig chosen in step 1 (`{DATE}_rigs.md`), tested on 8 held-out views no run trains on. Shapes: "
         + ", ".join(token_dir(root, t)[0] + (" re-rendered with hard-edged colour patches" if token_dir(root, t)[2] else "")
                     for t in tokens) +
         "; start meshes: MeshFlow (seed 0) on an FPS pick of 4,096 points of the rig's TSDF cloud (pipeline) or of "
         "clean GT samples (reference); colours from the TSDF cloud. 30k iterations, TS+ defaults otherwise "
         "(`slurm/routeA2.sbatch`, `scripts/tsplus_from_mesh.py`).", "",
         "| variant | what changes |", "|---|---|",
         "| E1 | vertices frozen: colours and opacities only (as before) |",
         "| E1bg | E1 with E2bg's random background: the frozen baseline of every random-background variant (added "
         "after the smoke test, job 43643607: with the vertices still frozen, the random background alone gave +3.3 dB "
         "held-out PSNR at 500 iterations, so E1 alone would credit the vertex motion with the background's gain) |",
         "| E2 | vertices move at TS+'s vertex learning rate 0.0015 -> 0.000015, from iteration 1k (as before) |",
         "| E2bg | + a random background colour every iteration; the photo is composited on the same colour with its "
         "alpha, so near-white triangles over the background cost something |",
         "| E2bgslow | + vertex learning rate x0.1 and vertices frozen until 5k, where E1's held-out PSNR has made "
         "72-87% of its gain (first Route A runs) |",
         "| (a) | + penalty on the umbrella Laplacian of the displacement V - V0: coherent moves are free |",
         "| (b) | + every vertex moves only along its start normal: V = V0 + t n0, Adam on the scalar t; no sliding |",
         "| (c) | + penalty on the umbrella Laplacian of V itself: the classic smoothing, shrinks and rounds |",
         "| (d) | Large Steps (Nicolet et al. 2021, `largesteps`): u = (I + 19 L) V optimised by AdamUniform, "
         "random background, frozen until 5k |", "",
         "(a) and (c) weights: lambda = g_rms / (kappa x median edge), g_rms the RMS photometric vertex gradient over the "
         "500 iterations before the vertices move; kappa 0.05 (strong) and 0.5 (weak). (d) at the paper's step size "
         "3e-2 and at 3e-3, both decayed x1/100 over 30k like TS+'s vertex rate. No strengths were given for (a), (c) "
         "and (d), so each runs at two.", "",
         f"Best variant (rule fixed before the runs): mean flipped faces < 5% and Chamfer after / before <= 1.05 over the "
         f"procedural runs, then the highest held-out PSNR. Valid: {', '.join(valid) or 'none'}; best: {best}."
         + (f" The before/after figure shows {VARIANTS[args.best][0]} ({args.best}), the best variant of step 2 "
            f"(`--best`); on these shapes it is {'' if args.best in valid else 'not '}valid by the rule."
            if args.best else ""), "",
         "## Tables", ""]
    L += tables(R, tokens, variants)
    if not args.no_figures and R:
        cf = figs / f"{args.date}_{args.name}_curves.png"
        curves_figure(R, tokens, variants, cf)
        L += ["", "## Figures", "", f"![held-out PSNR over iterations](figures/{cf.name})", ""]
        if args.best or best:
            bf = figs / f"{args.date}_{args.name}_before_after.jpg"
            before_after(root, R, tokens, args.best or best, bf,
                         label=args.figure_label or ("best variant of step 2" if args.best else
                                                     "best variant by the fixed rule"),
                         tag=args.best if args.figure_label else "best")
            L += [f"![before / after, best variant](figures/{bf.name})", ""]
    Path(args.summary).write_text(json.dumps(
        {"|".join(k): {kk: vv for kk, vv in r.items() if kk != "curve"} for k, r in R.items()}
        | {"best": best, "valid": valid} | ({"figure_variant": args.best} if args.best else {}), indent=1))
    out = Path(args.out)
    text = "\n".join(L) + "\n"
    if out.exists() and "<!-- interp -->" in out.read_text():
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        text = text.replace("<!-- interp -->\n<!-- /interp -->", keep, 1)
    out.write_text(text)
    print(f"[routeA2_report] -> {out}")


if __name__ == "__main__":
    main()
