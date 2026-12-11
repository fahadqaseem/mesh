"""Folds over training: e5nf without flips, with edge flips during training (every 500 / 100 iterations; every 500 plus
in-surface smoothing), and a5 for reference (plan of 11 Dec, second part, item B).

Fold = an interior edge whose two faces overlap along the vertices' own PCA normal axis (photo2mesh.mesh.connectivity,
the measure the flips themselves use). Runs without flips: from their vertex snapshots (curve_vertices.npz, every 500
iterations) with the start faces; runs with flips: the share their own curve records at each point (current faces).
Mean over the procedural-texture runs (control, both starts). Usage (p2m env, CPU, about a minute):
    python scripts/connectivity_figure.py --out docs/results/figures/2026-12-11_connectivity_folds.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from photo2mesh.mesh.connectivity import edge_folds, pca_axes

RUNS = [("e5nf", "outputs/routeA2", "e5nf: no flips", "#257de0"),
        ("e5nfF", "outputs/routeA2_flip", "flips every 500 iterations", "#f47230"),
        ("e5nfF100", "outputs/routeA2_flip", "flips every 100 iterations", "#00b894"),
        ("e5nfFt", "outputs/routeA2_flip", "flips every 500 + in-surface smoothing", "#f2a600"),
        ("a5", "outputs/routeA2", "a5 (main variant, no flips)", "#8c8c8c")]
SHAPES = [("thingi_105924", s) for s in ("tsdf", "gtref")]


def curve(root: str, tok: str, start: str, var: str) -> tuple[np.ndarray, np.ndarray] | None:
    run = Path(root) / tok / f"{start}_{var}"
    tr = json.loads((run / "tsplus_run.json").read_text()) if (run / "tsplus_run.json").exists() else None
    if tr is None:
        return None
    if tr.get("flip_every"):
        c = [(r["iteration"], r["fold_edge_share_pca"]) for r in tr["curve"] if r.get("fold_edge_share_pca") is not None]
        return np.array([x for x, _ in c]), np.array([y for _, y in c])
    z = np.load(run / "curve_vertices.npz")
    f = np.load(Path("outputs/routeA2") / tok / f"init_{start}.npz")["faces"].astype(np.int64)
    y = [edge_folds(v.astype(np.float64), f, axis_vertex=pca_axes(v.astype(np.float64)))["fold_edge_share"]
         for v in z["vertices"]]
    return z["iterations"], np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="docs/results/figures/2026-12-11_connectivity_folds.png")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=160)
    ends = []
    for var, root, label, col in RUNS:
        cs = [curve(root, tok, s, var) for tok, s in SHAPES]
        cs = [c for c in cs if c is not None]
        if not cs:
            continue
        n = min(len(c[0]) for c in cs)
        x, y = cs[0][0][:n], 100 * np.mean([c[1][:n] for c in cs], axis=0)
        ax.plot(x, y, color=col, lw=2, label=label, solid_capstyle="round")
        ends.append((y[-1], x[-1], label, col))
    ymax = max(e[0] for e in ends)
    gap, placed = 0.045 * ymax, []                                    # direct labels at the line ends, kept apart
    for yv, xv, label, col in sorted(ends):
        yl = max(yv, placed[-1] + gap) if placed else yv
        placed.append(yl)
        ax.annotate(f"{yv:.1f}%", (xv, yv), xytext=(xv + 250, yl), textcoords="data", va="center", fontsize=9,
                    color="#191919")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("fold edges, % of interior edges\n(along the vertices' own normal axis)")
    ax.set_title("Folds during training: thingi_105924, procedural texture, mean of the two starts", fontsize=11,
                 loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.set_xlim(0, 31_500)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"[connectivity_figure] wrote {args.out}: " + "; ".join(f"{lab} {yv:.1f}%" for yv, _, lab, _ in ends))


if __name__ == "__main__":
    main()
