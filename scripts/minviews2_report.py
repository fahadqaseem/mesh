"""Item C of the plan of 11 Dec, second part: TSDF min_views 2 as the default; the 24-view points and Route A's TSDF
starts rerun with it.

Usage (p2m env, CPU): python scripts/minviews2_report.py [--out docs/results/2026-12-11_minviews2_rerun.md]
Points, 12 set B shapes (rig_report.run_stats, the measures of the rig and min_views reports): step 1's <s>_v24
(min_views 1), item 4's <s>_v24mv2 (min_views 2, fused from item 4's VGGT pass) and <s>_v24m2 (the default now:
min_views 2 from a fresh VGGT pass, `RIGS=v24m2 slurm/rigs.sbatch`).
Route A (routeA2_report.load): step 2's TSDF-start runs (outputs/routeA2, start meshes from the v24 points) against
the same variants from the v24m2 points (outputs/routeA2_m2): E1bg (frozen), a5 (main), c5; thingi 105924, 697228,
77949 with the procedural texture (the runs step 2's rule averages) and 105924 with colour patches.
Question: how much of Route A's cleaning is left once min_views 2 removes the floaters before MeshFlow?
Writes the report (a hand-written <!-- interp --> block is kept) and outputs/minviews2_rerun.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rig_report  # noqa: E402
import tsdf_minviews_report as tmr  # noqa: E402  (registers v24, v24mv1-3 in rig_report.RIGS)
from routeA2_report import load  # noqa: E402

POINTS = {"v24": "min_views 1 (step 1)", "v24mv2": "min_views 2 (item 4, same VGGT pass as its min_views 1)",
          "v24m2": "min_views 2 (default now, fresh VGGT pass)"}
rig_report.RIGS.setdefault("v24m2", ("data/scenes_r24", None, POINTS["v24m2"]))
ROOTS = {"m1": ("outputs/routeA2", "min_views 1 (step 2)"), "m2": ("outputs/routeA2_m2", "min_views 2")}
TOKENS = ["105924", "697228", "77949", "105924p"]
PROC = ["105924", "697228", "77949"]
VARIANTS = ["E1bg", "a5", "c5"]
LABEL = {"E1bg": "E1bg (frozen)", "a5": "a5 (main)", "c5": "c5"}


def fmt(x: float | None, d: int = 2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def points_section(shapes: list[str]) -> tuple[list[str], dict]:
    R = {(s, k): tmr.row(st) for s in shapes for k in POINTS if (st := rig_report.run_stats(s, k)) is not None}
    done = [s for s in shapes if all((s, k) in R for k in POINTS)]
    keys = [("CD", "points Chamfer x100", 3), ("F1", "points F1@0.01", 3), ("NC", "points NC", 3),
            ("out", "outliers > 0.02 (%)", 1), ("uncovered", "GT surface uncovered @0.02 (%)", 1),
            ("mf_CD", "MeshFlow start: Chamfer x100", 3), ("mf_F1", "MeshFlow start: F1@0.01", 3),
            ("mf_NC", "MeshFlow start: NC", 3)]
    lower = {"CD", "out", "uncovered", "mf_CD"}
    L = [f"## 1. Points, mean over {len(done)} set B shapes (of {len(shapes)})", "",
         "| measure | " + " | ".join(POINTS.values()) + " | shapes where v24m2 beats v24 |",
         "|---|" + "---|" * (len(POINTS) + 1)]
    summ = {}
    for k, lab, d in keys:
        m = {r: mean([R[(s, r)][k] for s in done]) for r in POINTS}
        pairs = [(R[(s, "v24m2")][k], R[(s, "v24")][k]) for s in done
                 if R[(s, "v24m2")][k] is not None and R[(s, "v24")][k] is not None]
        better = sum((a < b) if k in lower else (a > b) for a, b in pairs)
        summ[k] = {"means": m, "v24m2_better": better, "n": len(pairs)}
        L.append(f"| {lab} | " + " | ".join(fmt(m[r], d) for r in POINTS) + f" | {better} of {len(pairs)} |")
    L += ["", "Per shape, points Chamfer x100 and MeshFlow start Chamfer x100 (v24 / v24mv2 / v24m2):", "",
          "| shape | points Chamfer | MeshFlow start Chamfer | outliers % |", "|---|---|---|---|"]
    for s in done:
        L.append(f"| {s[7:]} | " + " / ".join(fmt(R[(s, r)]["CD"], 3) for r in POINTS) + " | "
                 + " / ".join(fmt(R[(s, r)]["mf_CD"], 3) for r in POINTS) + " | "
                 + " / ".join(fmt(R[(s, r)]["out"], 1) for r in POINTS) + " |")
    return L, {"runs": {f"{s}|{k}": v for (s, k), v in R.items()}, "summary": summ, "shapes": done}


def routeA_section() -> tuple[list[str], dict]:
    R = {m: load(Path(root), TOKENS, VARIANTS) for m, (root, _) in ROOTS.items()}
    cols = [("CD_before", "start Chamfer x100", 3), ("CD_after", "Chamfer after x100", 3),
            ("CD_ratio", "Chamfer after / start", 3), ("flipped", "flipped %", 1), ("area_over_start", "area / start", 2),
            ("PSNR", "held-out PSNR", 2), ("PSNR_fg", "PSNR on the object", 2), ("PSNR_gain", "gain over frozen", 2)]
    L = ["## 2. Route A from the TSDF starts: min_views 1 (step 2) against min_views 2", "",
         f"Mean over the procedural-texture runs ({', '.join(PROC)}; the runs step 2's rule averages, TSDF start only). "
         "Each cell: min_views 1 -> min_views 2. Flipped and area / start against each run's own start.", "",
         "| variant | runs (1 / 2) | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    out = {}
    for v in VARIANTS:
        rows = {m: [R[m][(t, "tsdf", v)] for t in PROC if (t, "tsdf", v) in R[m]] for m in ROOTS}
        cell = []
        for k, _, d in cols:
            a, b = (mean([r.get(k) for r in rows[m]]) for m in ROOTS)
            if k == "flipped":
                a, b = (None if x is None else 100 * x for x in (a, b))
            cell.append(f"{fmt(a, d)} -> {fmt(b, d)}")
            out.setdefault(v, {})[k] = {"m1": a, "m2": b}
        L.append(f"| {LABEL[v]} | {len(rows['m1'])} / {len(rows['m2'])} | " + " | ".join(cell) + " |")
    L += ["", "Per run (TSDF start): start Chamfer, Chamfer after, flipped %, PSNR on the object; min_views 1 -> 2:", "",
          "| shape | variant | start Chamfer x100 | Chamfer after x100 | flipped % | PSNR on the object |",
          "|---|---|---|---|---|---|"]
    for t in TOKENS:
        for v in VARIANTS:
            a, b = (R[m].get((t, "tsdf", v)) for m in ROOTS)
            if a is None and b is None:
                continue
            g = lambda r, k, d, s=1.0: "-" if r is None or r.get(k) is None else f"{s * r[k]:.{d}f}"
            L.append(f"| {t} | {v} | {g(a, 'CD_before', 3)} -> {g(b, 'CD_before', 3)} | {g(a, 'CD_after', 3)} -> "
                     f"{g(b, 'CD_after', 3)} | {g(a, 'flipped', 1, 100)} -> {g(b, 'flipped', 1, 100)} | "
                     f"{g(a, 'PSNR_fg', 2)} -> {g(b, 'PSNR_fg', 2)} |")
    runs = {f"{m}|{t}|{i}|{v}": {k: x for k, x in r.items() if k not in ("curve", "geo_curve")}
            for m in ROOTS for (t, i, v), r in R[m].items()}
    return L, {"means": out, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="docs/results/2026-12-11_minviews2_rerun.md")
    ap.add_argument("--shapes", default="configs/step5_shapes.txt")
    args = ap.parse_args()
    shapes = [f"thingi_{s.strip()}" for s in Path(args.shapes).read_text().split() if s.strip()]
    Lp, jp = points_section(shapes)
    La, ja = routeA_section()
    L = ["# min_views 2 as the TSDF default: 24-view points and Route A's TSDF starts again (11 Dec, second plan, item C)",
         "", "Generated by `scripts/minviews2_report.py`. Points: `RIGS=v24m2 slurm/rigs.sbatch` (VGGT fp32, known focal, "
         "TSDF min_views 2, 1M points, camera alignment, protocol v1). Route A: `slurm/routeA2.sbatch` with PTS=v24m2, "
         "OUTROOT outputs/routeA2_m2 (start = MeshFlow seed 0 on an FPS pick of 4,096 points of the new cloud; GT "
         "cameras, 24 training views, 8 held-out views, 30k iterations, as step 2).", "",
         "<!-- interp -->", "<!-- /interp -->", ""] + Lp + [""] + La
    out = Path(args.out)
    if out.exists():                                      # keep the hand-written reading
        keep = re.search(r"<!-- interp -->.*?<!-- /interp -->", out.read_text(), re.S)
        if keep:
            L[L.index("<!-- interp -->")] = keep.group(0)
            L.remove("<!-- /interp -->")
    out.write_text("\n".join(L) + "\n")
    Path("outputs/minviews2_rerun.json").write_text(json.dumps({"points": jp, "routeA": ja}, indent=2, default=float))
    print(f"[minviews2_report] -> {out}; points on {len(jp['shapes'])} shapes; Route A means: "
          + "; ".join(f"{v} CD {ja['means'][v]['CD_after']['m1']} -> {ja['means'][v]['CD_after']['m2']}"
                      for v in VARIANTS if v in ja["means"]))


if __name__ == "__main__":
    main()
