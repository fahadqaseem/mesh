"""Figure of step 1 (plan of 10 Dec): point-cloud quality and VGGT cost against the number of views, set B.

Reads outputs/rig_report.json (written by scripts/rig_report.py; nothing is recomputed) and writes
docs/results/figures/2026-12-10_rigs.png: one small panel per measure, a thin grey line per shape and the mean over
the shapes in blue, the chosen rig (24 views) marked.

Usage: python scripts/rig_figure.py [--json outputs/rig_report.json] [--out docs/results/figures/2026-12-10_rigs.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RIGS = [("v8", 8), ("v12", 12), ("v24", 24), ("v30", 30)]
PANELS = [  # (title, getter, decimals as in the report's table, lower is better)
    ("Chamfer (points, x100)", lambda r: r["CD"], 2, True),
    ("F1@0.01", lambda r: r["F1@0.01"], 3, False),
    ("normal consistency", lambda r: r["NC"], 3, False),
    ("outliers > 0.02 (% of points)", lambda r: r["out@0.02"], 1, True),
    ("GT surface no view sees (%)", lambda r: 100 * r["unobserved"], 1, True),
    ("VGGT inference time, x the 8-view time (same GPU)", lambda r: r.get("vggt_infer_rel8"), 2, True),
]
BLUE, GREY, INK, BAND = "#257de0", "#c4c4c4", "#333333", "#eef3fb"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="outputs/rig_report.json")
    ap.add_argument("--out", default="docs/results/figures/2026-12-10_rigs.png")
    ap.add_argument("--chosen", type=int, default=24)
    args = ap.parse_args()
    d = json.loads(Path(args.json).read_text())
    shapes = sorted({k.split("|")[0] for k in d if "|" in k})
    x = np.array([n for _, n in RIGS])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
    for ax, (title, get, dec, lower) in zip(axes.ravel(), PANELS):
        ys = []
        for s in shapes:
            y = [get(d[f"{s}|{v}"]) if d.get(f"{s}|{v}") else None for v, _ in RIGS]
            y = np.array([np.nan if v is None else v for v in y], float)
            ys.append(y)
            ax.plot(x, y, color=GREY, lw=1, zorder=1)
        m = np.nanmean(np.array(ys), axis=0)
        ax.axvspan(args.chosen - 2, args.chosen + 2, color=BAND, zorder=0)
        ax.plot(x, m, color=BLUE, lw=2, marker="o", ms=6, zorder=3)
        for xi, mi in zip(x, m):
            ax.annotate(f"{mi:.{dec}f}", (xi, mi), textcoords="offset points", xytext=(0, 7), ha="center",
                        fontsize=8, color=INK)
        ax.set_title(f"{title}\n({'lower' if lower else 'higher'} is better)", fontsize=10, color=INK)
        ax.set_xticks(x)
        ax.set_xlabel("views", fontsize=9, color=INK)
        ax.tick_params(colors=INK, labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=6),
               plt.Line2D([], [], color=GREY, lw=1),
               plt.Rectangle((0, 0), 1, 1, color=BAND)]
    fig.legend(handles, [f"mean over the {len(shapes)} set B shapes", "one shape", f"chosen rig ({args.chosen} views)"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.suptitle("Step 1: more views on set B (Grid renders; VGGT, TSDF 1M points, protocol v1)", fontsize=11, color=INK)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"[rig_figure] {len(shapes)} shapes -> {args.out}")


if __name__ == "__main__":
    main()
