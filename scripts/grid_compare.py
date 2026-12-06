"""Set B on the Grid vs the Mac (step 4 of the 6 Dec plan): per-shape metrics and diagnostics for every difference.

Usage: python scripts/grid_compare.py [--out docs/results/2026-12-06_setb_grid_vs_mac.md]
Reads, for each set B shape s and rig (8 views: Grid <s>_grid8 vs Mac <s>_dense; 12 views over three rings: Grid
<s>_grid12r3 vs Mac <s>_v12r3):
  outputs/<grid run>/{eval/equal_count.json, eval/signed_offset.json, points/{cameras.npz,tsdf.json}, align/*}
  outputs/mac_ref/<mac run>/... (the same files, copied from the Mac)
Scores are the 19 Nov report's (scripts/ds_report.py score_new: exactly 1M points, protocol v1, exact-distance outliers,
signed offset). Diagnostics:
  - VGGT: predicted focal (intrinsic_pred, as a fraction of the known render focal), and camera centres / rotations in
    VGGT's own frame (first camera = identity, same on both machines), Grid vs Mac;
  - fusion: fused pixel and TSDF face counts (tsdf.json);
  - alignment: camera-fit RMS (sim3.json);
  - cloud vs cloud: symmetric mean nearest-neighbour distance between the Grid and the Mac aligned clouds (200k random
    points each, protocol frame: GT extent 1, x100 like Chamfer).
Writes the markdown report and outputs/setb_grid_vs_mac.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from photo2mesh.eval.protocol import unit_cube_transform
from photo2mesh.io import load_mesh, load_points_ply

O, M = Path("outputs"), Path("outputs/mac_ref")
SHAPES = [f"thingi_{i}" for i in Path("configs/step5_shapes.txt").read_text().split()]
RIGS = [("8 views (default)", "_grid8", "_dense"), ("12 views, three rings", "_grid12r3", "_v12r3")]
KEYS = [("CD", "Chamfer", 2), ("F1@0.01", "F1@0.01", 3), ("R_all@0.02", "recall all @0.02", 3),
        ("out@0.02", "outliers > 0.02 (%)", 1), ("offset", "signed offset", 4)]
THRESH = 0.1                                           # Chamfer difference that needs an explanation (Fahad, 6 Dec)


def scores(run: Path) -> dict:
    r = json.loads((run / "eval" / "equal_count.json").read_text())
    r["offset"] = json.loads((run / "eval" / "signed_offset.json").read_text())["signed_offset"]
    return r


def cameras(run: Path) -> dict:
    c = np.load(run / "points" / "cameras.npz")
    return {k: c[k] for k in c.files}


def cam_diff(a: dict, b: dict) -> dict:
    """Grid vs Mac VGGT cameras in VGGT's own frame: focal ratio, centre and rotation differences."""
    fa, fb = a["intrinsic_pred"][:, 0, 0], b["intrinsic_pred"][:, 0, 0]
    known = a["intrinsic"][0, 0, 0]
    ca, cb = a["cam_centres"], b["cam_centres"]
    spread = np.linalg.norm(cb - cb.mean(0), axis=1).mean()            # rig radius in VGGT units (Mac)
    ra, rb = Rotation.from_matrix(a["extrinsic"][:, :, :3]), Rotation.from_matrix(b["extrinsic"][:, :, :3])
    return {"focal_grid": float(fa.mean() / known), "focal_mac": float(fb.mean() / known),
            "focal_diff_pct": float(100 * np.abs(fa / fb - 1).max()),
            "centre_diff_pct": float(100 * np.linalg.norm(ca - cb, axis=1).max() / spread),
            "rot_diff_deg": float(np.degrees((ra * rb.inv()).magnitude()).max())}


def cloud_distance(a: Path, b: Path, shape: str, n: int = 200_000) -> float:
    gt = load_mesh(Path("data/scenes") / shape / "gt_normalized.ply")
    c, s = unit_cube_transform(gt)
    rng = np.random.default_rng(0)
    pa, pb = [(load_points_ply(p / "align" / "points_aligned.ply")["points"] - c) * s for p in (a, b)]
    pa, pb = pa[rng.choice(len(pa), min(n, len(pa)), replace=False)], pb[rng.choice(len(pb), min(n, len(pb)), replace=False)]
    return float(100 * (cKDTree(pb).query(pa)[0].mean() + cKDTree(pa).query(pb)[0].mean()))


def tsdf(run: Path) -> dict:
    f = run / "points" / "tsdf.json"
    return json.loads(f.read_text()) if f.exists() else {}


def ms(v, d: int) -> str:
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/2026-12-06_setb_grid_vs_mac.md")
    args = ap.parse_args()
    res = {}
    for label, g, m in RIGS:
        for s in SHAPES:
            ga, ma = O / f"{s}{g}", M / f"{s}{m}"
            if not (ga / "eval" / "equal_count.json").exists():
                print(f"missing {ga}"); continue
            sg, sm = scores(ga), scores(ma)
            tg, tm = tsdf(ga), tsdf(ma)
            res[(label, s)] = {
                "grid": {k: sg[k] for k, _, _ in KEYS}, "mac": {k: sm[k] for k, _, _ in KEYS},
                "cam": cam_diff(cameras(ga), cameras(ma)),
                "pixels": (tg.get("pixels_fused"), tm.get("pixels_fused")), "faces": (tg.get("faces"), tm.get("faces")),
                "cam_rms": (json.loads((ga / "align" / "sim3.json").read_text())["camera_rms"],
                            json.loads((ma / "align" / "sim3.json").read_text())["camera_rms"]),
                "cloud_dist": cloud_distance(ga, ma, s)}
    (O / "setb_grid_vs_mac.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, indent=2))

    L = ["# Set B on the Wayne State Grid vs the Mac", "",
         "Generated by `scripts/grid_compare.py` (6 Dec 2026). Grid: `slurm/setb_points.sbatch`, one NVIDIA L40S, "
         "torch 2.6.0+cu124, VGGT-1B fp32 from `ckpt/vggt`, Open3D 0.20.0. Mac: the 15 Nov (`_dense`) and 17 Nov "
         "(`_v12r3`) runs of the 19 Nov report (`docs/results/2026-11-19_views_focal.md`), copied to `outputs/mac_ref/`. "
         "Same renders (byte-identical), same config, same scoring (1M points, protocol v1, exact-distance outliers, "
         f"signed offset). Chamfer differences above {THRESH} are flagged.", ""]
    for label, g, m in RIGS:
        rows = [(s, res[(label, s)]) for s in SHAPES if (label, s) in res]
        if not rows:
            continue
        L += [f"## {label}: Grid `<s>{g}` vs Mac `<s>{m}`", "",
              "| metric | Grid | Mac | Grid - Mac (mean) | max abs diff |", "|---|---:|---:|---:|---:|"]
        for k, name, d in KEYS:
            a, b = np.array([r["grid"][k] for _, r in rows]), np.array([r["mac"][k] for _, r in rows])
            L.append(f"| {name} | {ms(a, d)} | {ms(b, d)} | {(a - b).mean():+.{d}f} | {np.abs(a - b).max():.{d}f} |")
        L += ["", "**Per shape** (Chamfer Grid / Mac / diff; outliers > 0.02 % Grid / Mac; VGGT focal (fraction of the "
              "known focal) Grid / Mac; camera centres and rotations Grid vs Mac in VGGT's frame (max over views, % of "
              "the rig radius, degrees); fused pixels Grid / Mac; cloud-to-cloud distance Grid vs Mac x100)", "",
              "| shape | Chamfer G / M | diff | out>0.02 G / M | focal G / M | centres % | rot deg | pixels G / M | cloud dist |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s, r in rows:
            dcd = r["grid"]["CD"] - r["mac"]["CD"]
            flag = " **>0.1**" if abs(dcd) > THRESH else ""
            c = r["cam"]
            px = f"{r['pixels'][0]:,} / {r['pixels'][1]:,}" if None not in r["pixels"] else "-"
            L.append(f"| {s} | {r['grid']['CD']:.2f} / {r['mac']['CD']:.2f} | {dcd:+.2f}{flag} | "
                     f"{r['grid']['out@0.02']:.1f} / {r['mac']['out@0.02']:.1f} | {c['focal_grid']:.3f} / {c['focal_mac']:.3f} | "
                     f"{c['centre_diff_pct']:.2f} | {c['rot_diff_deg']:.2f} | {px} | {r['cloud_dist']:.2f} |")
        n_flag = sum(abs(r["grid"]["CD"] - r["mac"]["CD"]) > THRESH for _, r in rows)
        L += ["", f"Shapes with |Chamfer diff| > {THRESH}: {n_flag} of {len(rows)}.", ""]
    L += ["<!-- interp -->", "<!-- /interp -->", ""]
    out = Path(args.out)
    if out.exists() and "<!-- interp -->" in out.read_text():               # keep a hand-written interpretation
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        L[-3:] = [keep, ""]
    out.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
