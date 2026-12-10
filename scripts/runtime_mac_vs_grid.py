"""Mac vs Grid runtime of the set B points runs (8 views; 12 views over three rings), per stage, from the logs.

Usage (p2m env, CPU, reads only small files, a few seconds):
    python scripts/runtime_mac_vs_grid.py [--out docs/results/2026-12-10_mac_vs_grid_runtime.md]
Writes the report's tables (a hand-written summary between <!-- interp --> and <!-- /interp --> is kept) and
outputs/runtime_mac_vs_grid.json.

Grid (6 Dec, one L40S, 8 CPUs, slurm/setb_points.sbatch, one run after another): thingi_84620 ran in test job
43616847 (07:17:46-07:19:25, 2 runs), the other 11 shapes in job 43616848 (07:20:06-07:33:49, 22 runs). Stage times from
the modification times of each run's files, in run order: run_points = previous run's last file (or the job start) ->
points/tsdf.json; align -> align/sim3.json; points_eval -> eval/points_v1.json; score_new -> eval/signed_offset.json.
Plus VGGT / fusion / sampling seconds from points/tsdf.json (vggt_s includes loading the checkpoint).

Mac (MacBook, fp32 on MPS, one job at a time under scripts/mem_guard.py), from outputs/mac_archive:
- run_points: mem_guard "seconds" of the whole process. 12 views: <s>_v12r3/points/mem_guard.json (17 Nov).
  8 views: <s>_ds/points/mem_guard_jf.json (19 Nov block: the same default 8-view VGGT + TSDF + 1M-point run as
  <s>_dense, plus writing raw.npz); <s>_dense itself was a resample of the 9 Nov 200k run, so it has no single time.
- align and points_eval: dense_queue/status.tsv "secs" of <s>_dense/align and /points_eval (14 Nov; whole seconds).
  Not logged for the 12-view runs.
- score_new (ds_report: 1M-point exact distances, equal_count.json + signed_offset.json): batch processes of 17 Nov
  that scored other variants in between (8 views: _dense, _dsg, _dsv per shape; 12 views: _v12, _v12r3). Per-run time =
  gap to the previous signed_offset.json written by the same batch, whatever its variant (whole seconds; the batch's
  first run has no gap).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

SHAPES = [f"thingi_{i}" for i in Path("configs/step5_shapes.txt").read_text().split()]
MAC = Path("outputs/mac_archive")
GRID_JOBS = {"43616847": ("2026-12-06T07:17:46", "2026-12-06T07:19:25"),     # thingi_84620 only
             "43616848": ("2026-12-06T07:20:06", "2026-12-06T07:33:49")}     # the other 11 shapes


def mtime(p: Path) -> float:
    return os.stat(p).st_mtime


def ts(iso: str) -> float:
    return datetime.fromisoformat(iso + "-05:00").timestamp()


def grid_runs() -> list[dict]:
    runs = []
    for s in SHAPES:
        for v in ("grid8", "grid12r3"):
            r = Path("outputs") / f"{s}_{v}"
            t = [mtime(r / x) for x in ("points/tsdf.json", "align/sim3.json", "eval/points_v1.json", "eval/signed_offset.json")]
            runs.append((t, s, v, json.loads((r / "points" / "tsdf.json").read_text())))
    rows, t_prev, job_prev = [], None, None
    for t, s, v, info in sorted(runs):                                   # run order = time order
        job = next(j for j, (a, b) in GRID_JOBS.items() if ts(a) <= t[0] <= ts(b))
        start = ts(GRID_JOBS[job][0]) if job != job_prev else t_prev
        rows.append({"shape": s, "rig": "8" if v == "grid8" else "12r3", "job": job, "run_points": t[0] - start,
                     "align": t[1] - t[0], "points_eval": t[2] - t[1], "score_new": t[3] - t[2],
                     "total": t[3] - start, "vggt_s": info["vggt_s"], "fuse_s": info["fuse_s"], "sample_s": info["sample_s"]})
        t_prev, job_prev = t[3], job
    return rows


def queue_secs(status: Path) -> dict[str, int]:
    out = {}
    for line in status.read_text().splitlines():
        f = line.split("\t")
        m = re.search(r"secs=(\d+)", line)
        if len(f) > 4 and f[3] == "ok" and m:
            out[f[2]] = int(m.group(1))
    return out


def mac_runs() -> list[dict]:
    dense = queue_secs(MAC / "dense_queue" / "status.tsv")
    rows = []
    for rig, run, guard in (("8", "_ds", "mem_guard_jf.json"), ("12r3", "_v12r3", "mem_guard.json")):
        so = [mtime(MAC / f"{s}{'_dense' if rig == '8' else '_v12r3'}" / "eval" / "signed_offset.json") for s in SHAPES]
        batch = sorted(mtime(p) for p in MAC.glob("*/eval/signed_offset.json") if min(so) - 600 <= mtime(p) <= max(so) + 1)
        gap = {}
        for x in so:                                                     # gap to the previous file of the same batch
            prev = [b for b in batch if b < x]
            gap[x] = x - prev[-1] if prev and x - prev[-1] < 600 else None
        for k, s in enumerate(SHAPES):
            g = json.loads((MAC / f"{s}{run}" / "points" / guard).read_text())
            info = json.loads((MAC / f"{s}{run}" / "points" / "tsdf.json").read_text())
            row = {"shape": s, "rig": rig, "run_points": g["seconds"], "vggt_s": info["vggt_s"], "fuse_s": info["fuse_s"],
                   "sample_s": info["sample_s"], "score_new": gap[so[k]],
                   "align": dense.get(f"{s}_dense/align") if rig == "8" else None,
                   "points_eval": dense.get(f"{s}_dense/points_eval") if rig == "8" else None}
            rows.append(row)
    return rows


def summary(rows: list[dict], rig: str, key: str) -> tuple[float | None, int]:
    x = [r[key] for r in rows if r["rig"] == rig and r[key] is not None]
    return (float(np.mean(x)), len(x)) if x else (None, 0)


def fmt(x, n=None, digits=1):
    if x is None:
        return "not logged"
    s = f"{x:.{digits}f}"
    return s if n in (None, 12) else f"{s} ({n} runs)"


STAGES4 = ("run_points", "align", "points_eval", "score_new")


def mac_totals(m: list[dict], rig: str) -> tuple[float, float]:
    """(logged seconds, estimate with each unlogged stage filled by the Mac's mean of that stage over logged runs)."""
    means = {c: float(np.mean([r[c] for r in m if r[c] is not None])) for c in STAGES4}
    logged = sum(r[c] for r in m if r["rig"] == rig for c in STAGES4 if r[c] is not None)
    filled = sum(means[c] for r in m if r["rig"] == rig for c in STAGES4 if r[c] is None)
    return logged, logged + filled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/2026-12-10_mac_vs_grid_runtime.md")
    args = ap.parse_args()
    g, m = grid_runs(), mac_runs()
    stages = [("run_points", "run_points.py (VGGT load + inference, TSDF, 1M points)"), ("vggt_s", "of which VGGT (load + inference)"),
              ("fuse_s", "of which TSDF fusion"), ("sample_s", "of which sampling 1M points"), ("align", "align.py"),
              ("points_eval", "points_eval.py (protocol v1 on the cloud)"), ("score_new", "score_new (exact distances, outliers, offset)")]
    L = ["# Set B on the Mac vs the Grid: runtime per run and in total (2026-12-10)", "",
         "<!-- interp -->", "<!-- /interp -->", "",
         "## Tables", "",
         "Generated by `scripts/runtime_mac_vs_grid.py` (sources and how each stage is timed: its docstring); the summary "
         "above is written by hand. Set B = 12 shapes x 2 rigs (8 views; 12 views over three rings) = 24 runs. VGGT fp32 on "
         "both machines (Mac: MPS; Grid: one L40S, 8 CPU cores).", "",
         "### Seconds per run, by stage (mean over the 12 shapes)", "",
         "| stage | Mac 8 views | Grid 8 views | Mac 12 views | Grid 12 views |", "|---|---|---|---|---|"]
    for key, label in stages:
        cells = []
        for rig in ("8", "12r3"):
            cells += [fmt(*summary(m, rig, key)), fmt(*summary(g, rig, key))]
        L.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    warm = [r for r in g if not (r["shape"] == "thingi_84620" and r["rig"] == "8")]
    for key in ("run_points", "vggt_s"):
        x = [r[key] for r in warm if r["rig"] == "8"]
        L.append(f"| Grid 8 views without the first run of the day ({key}; thingi_84620 read the checkpoint cold) | | "
                 f"{np.mean(x):.1f} (11 runs) | | |")
    tot = {k: sum(r["total"] for r in g if r["rig"] == k) for k in ("8", "12r3")}
    jobs = {j: ts(b) - ts(a) for j, (a, b) in GRID_JOBS.items()}
    mt = {k: mac_totals(m, k) for k in ("8", "12r3")}
    L += ["", "### Totals for the 24 runs", "",
          "| | 8 views (12 runs) | 12 views (12 runs) | all 24 runs |", "|---|---|---|---|",
          f"| Grid, sum of the runs | {tot['8']:.0f} s | {tot['12r3']:.0f} s | {sum(tot.values()):.0f} s = {sum(tot.values()) / 60:.1f} min |",
          f"| Grid, job time | | | {sum(jobs.values()):.0f} s = {sum(jobs.values()) / 60:.1f} min: job 43616847 {jobs['43616847']:.0f} s "
          f"(thingi_84620, 2 runs) + job 43616848 {jobs['43616848']:.0f} s (22 runs) |",
          f"| Mac, sum of the logged stages | {mt['8'][0]:.0f} s | {mt['12r3'][0]:.0f} s | {mt['8'][0] + mt['12r3'][0]:.0f} s = "
          f"{(mt['8'][0] + mt['12r3'][0]) / 60:.1f} min |",
          f"| Mac, estimate with the unlogged stages filled by the Mac's means | {mt['8'][1]:.0f} s | {mt['12r3'][1]:.0f} s | "
          f"{mt['8'][1] + mt['12r3'][1]:.0f} s = {(mt['8'][1] + mt['12r3'][1]) / 60:.1f} min |"]
    L += ["", "### Per shape: run_points and VGGT, seconds", "",
          "| shape | Mac run_points 8 / 12 views | Grid run_points 8 / 12 views | Mac VGGT 8 / 12 | Grid VGGT 8 / 12 |", "|---|---|---|---|---|"]
    for sh in SHAPES:
        mm = {r["rig"]: r for r in m if r["shape"] == sh}
        gg = {r["rig"]: r for r in g if r["shape"] == sh}
        L.append(f"| {sh} | {mm['8']['run_points']:.1f} / {mm['12r3']['run_points']:.1f} | {gg['8']['run_points']:.1f} / "
                 f"{gg['12r3']['run_points']:.1f} | {mm['8']['vggt_s']:.1f} / {mm['12r3']['vggt_s']:.1f} | "
                 f"{gg['8']['vggt_s']:.1f} / {gg['12r3']['vggt_s']:.1f} |")
    f0 = lambda x: "not logged" if x is None else f"{x:.0f}"
    L += ["", "### Per shape: CPU scoring, seconds (Mac logs whole seconds)", "",
          "| shape | Mac points_eval 8 views | Grid points_eval 8 / 12 views | Mac score_new 8 / 12 views | Grid score_new 8 / 12 views |",
          "|---|---|---|---|---|"]
    for sh in SHAPES:
        mm = {r["rig"]: r for r in m if r["shape"] == sh}
        gg = {r["rig"]: r for r in g if r["shape"] == sh}
        L.append(f"| {sh} | {f0(mm['8']['points_eval'])} | {gg['8']['points_eval']:.1f} / {gg['12r3']['points_eval']:.1f} | "
                 f"{f0(mm['8']['score_new'])} / {f0(mm['12r3']['score_new'])} | {gg['8']['score_new']:.1f} / {gg['12r3']['score_new']:.1f} |")
    data = {"grid": g, "mac": m, "grid_total_s": tot, "grid_job_s": jobs,
            "mac_logged_s": {k: v[0] for k, v in mt.items()}, "mac_estimate_s": {k: v[1] for k, v in mt.items()}}
    Path("outputs/runtime_mac_vs_grid.json").write_text(json.dumps(data, indent=2))
    out = Path(args.out)
    text = "\n".join(L) + "\n"
    if out.exists() and "<!-- interp -->" in out.read_text():          # keep the hand-written summary
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        text = text.replace("<!-- interp -->\n<!-- /interp -->", keep, 1)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
