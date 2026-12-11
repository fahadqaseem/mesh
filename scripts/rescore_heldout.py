"""Score finished runs again after their held-out photos changed (11 Dec, step 3: ShapeNet held-out photos).

TS+'s render.py saves each held-out photo it was given as test/ours_<it>/gt/<k>.png (byte-identical to the scene's
test/heldout_XXX.png) and metrics.py scores the renders against those copies. The test photos play no part in
training, so a run whose held-out photos were replaced (scripts/shapenet_consistent_heldout.py) only needs its gt
copies swapped and metrics.py run again; the renders stay.

  prepare --root outputs/routeA_shapenet   for every finished run (eval.json present) whose gt copies differ from its
      scene's test photos: results.json / per_view.json -> *_heldout_v1.json (once), gt copies replaced; prints the
      runs (one per line) for metrics.py.
  finish <run> ...   after metrics.py: eval.json's PSNR / SSIM / LPIPS from the new results.json, the old values under
      heldout_v1. train.log's held-out curve (psnr_curve) stays as measured, against the first photos.

slurm/heldout_rescore.sbatch runs both around TS+'s metrics.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


def latest_test_dir(run: Path) -> Path | None:
    outs = sorted(run.glob("test/ours_*"), key=lambda q: int(q.name.split("_")[-1]))
    return outs[-1] if outs else None


def stale_views(run: Path) -> list[tuple[Path, Path]]:
    """(scene photo, gt copy) for every held-out view whose copy in the run differs from the scene's photo now."""
    scene = run.parent / "scene"
    d = latest_test_dir(run)
    tf = scene / "transforms_test.json"
    if d is None or not tf.exists():
        return []
    out = []
    for k, fr in enumerate(json.loads(tf.read_text())["frames"]):
        new, gt = scene / f"{fr['file_path']}.png", d / "gt" / f"{k:05d}.png"
        if not new.exists() or not gt.exists():
            continue
        a = np.asarray(Image.open(new).convert("RGB"))
        b = np.asarray(Image.open(gt).convert("RGB"))
        if a.shape != b.shape:
            raise SystemExit(f"{gt}: {b.shape}, the scene photo {new} is {a.shape}")
        if (a != b).any():
            out.append((new, gt))
    return out


def prepare(root: Path) -> None:
    for run in sorted(p.parent for p in root.glob("*/*/eval.json")):
        if not (run / "results.json").exists():
            continue
        views = stale_views(run)
        if not views:
            continue
        for name in ("results", "per_view"):
            src, dst = run / f"{name}.json", run / f"{name}_heldout_v1.json"
            if src.exists() and not dst.exists():
                shutil.copyfile(src, dst)
        for new, gt in views:
            shutil.copyfile(new, gt)
        print(run)


def finish(runs: list[Path]) -> None:
    for run in runs:
        res = json.loads((run / "results.json").read_text())
        app = next(iter(res.values()))
        ev_path = run / "eval.json"
        ev = json.loads(ev_path.read_text())
        if "heldout_v1" not in ev:
            ev["heldout_v1"] = {k: ev.get(k) for k in ("PSNR", "SSIM", "LPIPS")}
        ev.update({k: app[k] for k in ("PSNR", "SSIM", "LPIPS")})
        ev["heldout_photos"] = (f"rescored {datetime.now():%Y-%m-%d %H:%M} against held-out photos in the training "
                                "photos' draw order (scripts/shapenet_consistent_heldout.py); psnr_curve is train.log's, "
                                "against the first photos")
        ev_path.write_text(json.dumps(ev, indent=1))
        print(f"[rescore] {run}: PSNR {ev['heldout_v1']['PSNR']:.2f} -> {ev['PSNR']:.2f}, "
              f"SSIM {ev['heldout_v1']['SSIM']:.3f} -> {ev['SSIM']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    f = sub.add_parser("finish")
    f.add_argument("runs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(Path(args.root))
    else:
        finish([Path(r) for r in args.runs])


if __name__ == "__main__":
    main()
