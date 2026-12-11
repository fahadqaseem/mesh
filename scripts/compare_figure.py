"""Compact before / after of two Route A variants side by side, one row per shape (for the meeting summary).

Usage (p2m env, CPU job: renders meshes with OSMesa):
    python scripts/compare_figure.py --root outputs/routeA2 --tokens "105924 697228 77949 105924p" \
        --variants "c5 a5" --inp tsdf --summary outputs/routeA2_summary.json \
        --out docs/results/figures/2026-12-11_c5_vs_a5.jpg
Columns: start mesh | each variant's mesh (flat-shaded, edges drawn) | held-out photo | frozen render (E1bg) | each
variant's render. The view is the held-out view routeA2_report's figure uses (tsplus_report.test_view).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from photo2mesh.viz import render_mesh  # noqa: E402
from routeA2_report import VARIANTS, frozen_base, token_dir  # noqa: E402
from tsplus_report import render_dir, render_dir_ok, test_view  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="outputs/routeA2")
    ap.add_argument("--tokens", default="105924 697228 77949 105924p")
    ap.add_argument("--variants", default="c5 a5")
    ap.add_argument("--inp", default="tsdf")
    ap.add_argument("--summary", default="outputs/routeA2_summary.json")
    ap.add_argument("--out", default="docs/results/figures/2026-12-11_c5_vs_a5.jpg")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root, tokens, movers, inp = Path(args.root), args.tokens.split(), args.variants.split(), args.inp
    S = json.loads(Path(args.summary).read_text())
    base = frozen_base(movers[0])
    ncol = 1 + len(movers) + 2 + len(movers)
    fig, axes = plt.subplots(len(tokens), ncol, figsize=(2.45 * ncol, 2.75 * len(tokens)))
    axes = np.atleast_2d(axes)
    size = 640
    for r, tok in enumerate(tokens):
        s, d, patch = token_dir(root, tok)
        scene_dir = d / "scene"
        runs = {v: d / f"{inp}_{v}" for v in [base] + movers}
        k, name = test_view(scene_dir, runs[movers[0]])
        c2w = np.array(json.loads((scene_dir / "transforms_test.json").read_text())["frames"][k]["transform_matrix"])
        a = np.load(d / f"init_{inp}.npz")
        v0, f = a["vertices"].astype(np.float64), a["faces"]
        img = lambda p: np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)) / 255.0
        rend = lambda run: img(render_dir(run) / f"{k:05d}.png") if render_dir_ok(run) else np.ones((size, size, 3))
        e = {v: S[f"{tok}|{inp}|{v}"] for v in [base] + movers}
        wires = [render_mesh(v0, f, c2w, size, wire=True)]
        wires += [render_mesh(np.load(runs[v] / "tsplus_mesh.npz")["vertices"].astype(np.float64), f, c2w, size, wire=True)
                  for v in movers]
        photo = img(scene_dir / "test" / f"{name}.png")
        lab = s + (" (colour patches)" if patch else "")
        panels = [(wires[0], f"{lab}\nstart: Chamfer {e[movers[0]]['CD_before']:.2f}")]
        panels += [(w, f"{v} mesh\nChamfer {e[v]['CD_after']:.2f}; flipped {100 * e[v]['flipped']:.1f}%")
                   for v, w in zip(movers, wires[1:])]
        panels += [(photo, "held-out photo\n(not trained on)"),
                   (rend(runs[base]), f"{base} render (frozen)\nPSNR {e[base]['PSNR']:.2f}, object {e[base]['PSNR_fg']:.2f}")]
        panels += [(rend(runs[v]), f"{v} render\nPSNR {e[v]['PSNR']:.2f}, object {e[v]['PSNR_fg']:.2f}") for v in movers]
        fg = np.any([(im < 0.98).any(2) for im in (wires[0], photo)], 0)
        ys, xs = np.nonzero(fg)
        h = int(max(np.ptp(ys), np.ptp(xs)) / 2 * 1.06) + 6
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        for c, (im, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xlim(cx - h, cx + h)
            ax.set_ylim(cy + h, cy - h)
            ax.set_title(title, fontsize=7.5, loc="left")
            ax.set_axis_off()
    names = ", ".join(f"{v} = {VARIANTS[v][0]}" for v in movers)
    fig.suptitle(f"Route A from the {'pipeline TSDF' if inp == 'tsdf' else 'clean GT-point'} start meshes: {names}. "
                 "PSNR: mean over the 8 held-out views, whole image and on the object (inside the GT silhouette).",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, pil_kwargs={"quality": 88})
    print(f"[compare_figure] -> {out}")


if __name__ == "__main__":
    main()
