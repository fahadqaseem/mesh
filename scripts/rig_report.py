"""Step 1 of the 10 Dec plan: set B at 8 / 12 / 24 / 30 views, one table.

Usage (p2m env, CPU): python scripts/rig_report.py [--out docs/results/2026-12-10_rigs.md]
Reads the runs of slurm/rigs.sbatch (outputs/<s>_v8, _v12, _v24, _v30 and their <run>k4fps MeshFlow meshes) and the
scenes of slurm/render_rigs.sbatch. Per shape and rig:
- points vs GT (protocol v1, 1M points; ds_report.score_new): Chamfer, F1@0.01 / 0.02, NC, outliers > 0.02,
  recall of the GT surface by all points @0.02;
- unobserved: share of 100,000 GT surface samples that no input view sees (outside every image, or hidden; the test of
  scripts/gt_regions.py with this rig's cameras);
- open boundary of the TSDF fusion mesh (points/tsdf_mesh.ply, mapped into the protocol frame with align/sim3.json):
  total length of edges used by one face, in object sizes (protocol frame: largest GT extent 1), and of the MeshFlow
  start mesh of Route A (FPS 4,096 pick, seed 0): boundary edges and length;
- VGGT: checkpoint load and inference time, GPU peak (points/tsdf.json, src/photo2mesh/points/vggt_points.py).
Also checks the Grid renders (data/scenes_r24) against the Mac renders of the same rig (data/scenes_low).
Writes the report (the hand-written summary between <!-- interp --> and <!-- /interp --> is kept) and
outputs/rig_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from photo2mesh.eval.metrics import sample_surface

sys.path.insert(0, str(Path(__file__).parent))
from conf_report import normalised  # noqa: E402
from gt_regions import VIS_TOL, cast, project, scene_of  # noqa: E402

RIGS = {"v8": ("data/scenes_r24", [0, 2, 4, 6, 9, 11, 13, 15], "8 views (2 rings x 4: 20, 50 deg)"),
        "v12": ("data/scenes_r24", [0, 2, 4, 6, 9, 11, 13, 15, 17, 19, 21, 23], "12 views (3 rings x 4: 20, 50, -10 deg)"),
        "v24": ("data/scenes_r24", None, "24 views (3 rings x 8)"),
        "v30": ("data/scenes_r30", None, "30 views (3 rings x 10)")}
O = Path("outputs")


def unobserved(shape: str, scene: Path, ids: list[int] | None) -> float:
    """Share of GT surface samples that no input view sees (gt_regions.py's visibility test)."""
    _, g, centre, scale = normalised(shape)
    sc = scene_of(g)
    p = sample_surface(g, 100_000)[0].astype(np.float64)
    meta = json.loads((scene / "gt_transform.json").read_text())
    c2w = np.load(scene / "gt_cam_poses.npy")
    if ids is not None:
        c2w = c2w[ids]
    size = int(meta["size"])
    f = (size / 2) / np.tan(np.deg2rad(meta["yfov_deg"]) / 2)
    seen = np.zeros(len(p), bool)
    for c, r in zip((c2w[:, :3, 3] - centre) * scale, np.transpose(c2w[:, :3, :3], (0, 2, 1))):
        _, _, ins = project(p, c, r, f, size)
        d = p - c
        dist = np.linalg.norm(d, axis=1)
        seen |= ins & (cast(sc, np.broadcast_to(c, p.shape), d / dist[:, None]) > dist - VIS_TOL)
    return float(1 - seen.mean())


def boundary(v: np.ndarray, f: np.ndarray) -> dict:
    """Open boundary of a triangle mesh after merging duplicate vertices: edges used by one face, their total length."""
    m = trimesh.Trimesh(v, f, process=True)
    e, n = np.unique(m.edges_sorted, axis=0, return_counts=True)
    b = e[n == 1]
    return {"boundary_edges": int(len(b)),
            "boundary_length": float(np.linalg.norm(m.vertices[b[:, 0]] - m.vertices[b[:, 1]], axis=1).sum())}


def run_stats(shape: str, rig: str) -> dict | None:
    r = O / f"{shape}_{rig}"
    if not (r / "eval" / "signed_offset.json").exists():
        return None
    out = json.loads((r / "eval" / "equal_count.json").read_text())
    out["offset"] = json.loads((r / "eval" / "signed_offset.json").read_text())["signed_offset"]
    out.update({k: v for k, v in json.loads((r / "points" / "tsdf.json").read_text()).items()
                if k.startswith("vggt_") or k in ("faces", "pixels_fused")})
    _, _, centre, scale = normalised(shape)
    if (r / "points" / "tsdf_mesh.ply").exists():
        sim = json.loads((r / "align" / "sim3.json").read_text())
        m = trimesh.load(r / "points" / "tsdf_mesh.ply", process=False)
        v = sim["s"] * np.asarray(m.vertices, np.float64) @ np.asarray(sim["R"]).T + np.asarray(sim["t"])
        out["tsdf_mesh"] = boundary((v - centre) * scale, np.asarray(m.faces))
    mf = O / f"{shape}_{rig}k4fps" / "mesh"
    if (mf / "meshflow_s0.json").exists():
        j = json.loads((mf / "meshflow_s0.json").read_text())
        m = trimesh.load(mf / "meshflow_s0.ply", process=False)
        out["meshflow"] = {k: j[k] for k in ("CD", "NC", "F1@0.01", "V", "F")} | \
            boundary((np.asarray(m.vertices, np.float64) - centre) * scale, np.asarray(m.faces))
    scene, ids, _ = RIGS[rig]
    out["unobserved"] = unobserved(shape, Path(scene) / shape, ids)
    return out


def render_check(shapes: list[str]) -> dict:
    """Grid renders (data/scenes_r24) against the Mac renders of the same rig (data/scenes_low), 0-255 levels."""
    diffs, big = [], []
    for s in shapes:
        a_dir, b_dir = Path("data/scenes_r24") / s / "images_tex", Path("data/scenes_low") / s / "images_tex"
        for a in sorted(a_dir.glob("view_*.png")):
            b = b_dir / a.name
            if b.exists():
                d = np.abs(np.asarray(Image.open(a).convert("RGB"), np.int16) - np.asarray(Image.open(b).convert("RGB"), np.int16))
                diffs.append(float(d.mean())), big.append(float((d.max(-1) > 8).mean()))
    return {"images": len(diffs), "mean_abs_diff": float(np.mean(diffs)) if diffs else None,
            "max_image_mean_abs_diff": float(np.max(diffs)) if diffs else None,
            "pixels_off_by_more_than_8": float(np.mean(big)) if big else None}


def f2(x: float | None, d: int = 2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def ms(v: list[float], d: int) -> str:
    v = np.asarray([x for x in v if x is not None], float)
    return "-" if len(v) == 0 else (f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}")


COLS = [  # (label, getter, decimals, lower is better)
    ("Chamfer (points)", lambda r: r["CD"], 2, True),
    ("F1@0.01", lambda r: r["F1@0.01"], 3, False),
    ("F1@0.02", lambda r: r["F1@0.02"], 3, False),
    ("NC", lambda r: r["NC"], 3, False),
    ("outliers > 0.02 (%)", lambda r: r["out@0.02"], 1, True),
    ("recall all @0.02", lambda r: r["R_all@0.02"], 3, False),
    ("unobserved GT surface (%)", lambda r: 100 * r["unobserved"], 1, True),
    ("TSDF mesh open boundary (object sizes)", lambda r: (r.get("tsdf_mesh") or {}).get("boundary_length"), 1, True),
    ("MeshFlow start mesh: boundary edges", lambda r: (r.get("meshflow") or {}).get("boundary_edges"), 0, True),
    ("MeshFlow start mesh: Chamfer", lambda r: (r.get("meshflow") or {}).get("CD"), 2, True),
    ("VGGT inference (s)", lambda r: r.get("vggt_infer_s"), 2, True),
    ("VGGT inference / 8 views (same GPU)", lambda r: r.get("vggt_infer_rel8"), 2, True),
    ("VGGT checkpoint load (s)", lambda r: r.get("vggt_load_s"), 1, True),
    ("VGGT GPU peak allocated (GB)", lambda r: r.get("vggt_gpu_peak_allocated_gb"), 1, True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=None, help="default: configs/step5_shapes.txt")
    ap.add_argument("--out", default="docs/results/2026-12-10_rigs.md")
    args = ap.parse_args()
    ids = (args.shapes or Path("configs/step5_shapes.txt").read_text()).split()
    shapes = [f"thingi_{i}" for i in ids]
    R = {(s, v): run_stats(s, v) for s in shapes for v in RIGS}
    for (s, v), r in R.items():
        print(f"[rig_report] {s} {v}: " + ("missing" if r is None else
              f"CD {r['CD']:.2f} unobserved {100 * r['unobserved']:.1f}%"), flush=True)
    for (s, v), r in R.items():                    # one array task per shape: all its rigs ran on the same GPU
        base = R.get((s, "v8"))
        if r and base and r.get("vggt_infer_s") and base.get("vggt_infer_s"):
            r["vggt_infer_rel8"] = r["vggt_infer_s"] / base["vggt_infer_s"]
    devices = sorted({r.get("vggt_device_name") or "not recorded" for r in R.values() if r})
    chk = render_check(shapes)
    Path("outputs/rig_report.json").write_text(json.dumps({"|".join(k): v for k, v in R.items()} | {"render_check": chk}, indent=1))

    L = ["# Camera rigs on set B: 8 / 12 / 24 / 30 views (2026-12-10)", "", "<!-- interp -->", "<!-- /interp -->", "",
         "## Table", "",
         f"Generated by `scripts/rig_report.py` from `slurm/rigs.sbatch` ({len(shapes)} set B shapes, mean ± std over "
         "shapes; default config: VGGT fp32, known focal, TSDF, 1M points, camera alignment; protocol v1). All rigs "
         "are rendered by the same renderer: 8 and 12 views are subsets of the 24-view render. Unobserved = share of the "
         "GT surface no input view sees. Open boundary lengths in object sizes (largest GT extent = 1). MeshFlow start "
         "mesh = MeshFlow (seed 0) on an FPS pick of 4,096 points of the cloud, the Route A start.", "",
         "| rig | " + " | ".join(c[0] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for v, (_, _, lbl) in RIGS.items():
        rs = [R[(s, v)] for s in shapes if R[(s, v)]]
        L.append(f"| {lbl} ({len(rs)}) | " + " | ".join(ms([g(r) for r in rs], d) for _, g, d, _ in COLS) + " |")
    if len(devices) > 1:                           # time depends on the GPU the shape's task got
        L += ["", "VGGT inference time (s) by GPU (the table above mixes them; the ratio to 8 views does not):", "",
              "| rig | " + " | ".join(f"{d} (shapes)" for d in devices) + " |", "|---|" + "---|" * len(devices)]
        for v, (_, _, lbl) in RIGS.items():
            cells = []
            for d in devices:
                x = [R[(s, v)].get("vggt_infer_s") for s in shapes
                     if R[(s, v)] and (R[(s, v)].get("vggt_device_name") or "not recorded") == d]
                cells.append(f"{ms(x, 2)} ({len(x)})")
            L.append(f"| {lbl} | " + " | ".join(cells) + " |")
    else:
        L += ["", f"GPU: {devices[0] if devices else '-'} for every run."]
    L += ["", f"Shapes better than at 12 views (of those with both runs):", "",
          "| rig | " + " | ".join(c[0] for c in COLS[:10]) + " |", "|---|" + "---|" * 10]
    for v in ("v8", "v24", "v30"):
        cells = []
        for _, g, d, low in COLS[:10]:
            pairs = [(g(R[(s, "v12")]), g(R[(s, v)])) for s in shapes if R[(s, "v12")] and R[(s, v)]]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            cells.append(f"{sum((b < a) if low else (b > a) for a, b in pairs)}/{len(pairs)}" if pairs else "-")
        L.append(f"| {RIGS[v][2]} | " + " | ".join(cells) + " |")
    L += ["", "## Per shape: Chamfer (points) and unobserved GT surface (%)", "",
          "| shape | " + " | ".join(f"{v} Chamfer | {v} unobserved" for v in RIGS) + " |", "|---|" + "---|" * (2 * len(RIGS))]
    for s in shapes:
        L.append(f"| {s} | " + " | ".join(
            f"{R[(s, v)]['CD']:.2f} | {100 * R[(s, v)]['unobserved']:.1f}" if R[(s, v)] else "- | -" for v in RIGS) + " |")
    old = {"v8": "grid8", "v12": "grid12r3"}      # set B of 6 Dec: same cameras, Mac renders (data/scenes_low)
    L += ["", "## Reproduction: 8 and 12 views against set B of 6 Dec (same cameras, Mac renders)", "",
          "The 8- and 12-view rigs here are the cameras of the earlier set B runs (`<shape>_grid8`, `<shape>_grid12r3`, "
          "VGGT on the Mac renders). Differences come from the renders (Grid vs Mac, see the renderer check), the GPU "
          "and VGGT's own run-to-run noise.", "",
          "| rig | metric | set B, Mac renders | now, Grid renders | mean difference | largest per-shape difference |",
          "|---|---|---|---|---|---|"]
    for v, o in old.items():
        pairs = []
        for s in shapes:
            f = O / f"{s}_{o}" / "eval" / "equal_count.json"
            if R[(s, v)] and f.exists():
                pairs.append((json.loads(f.read_text()), R[(s, v)]))
        for k, lbl, d in (("CD", "Chamfer", 2), ("F1@0.01", "F1@0.01", 3), ("out@0.02", "outliers > 0.02 (%)", 1)):
            if not pairs:
                continue
            a_, b_ = np.array([p[0][k] for p in pairs]), np.array([p[1][k] for p in pairs])
            i = int(np.argmax(np.abs(b_ - a_)))
            L.append(f"| {RIGS[v][2]} ({len(pairs)}) | {lbl} | {a_.mean():.{d}f} | {b_.mean():.{d}f} | "
                     f"{(b_ - a_).mean():+.{d}f} | {(b_ - a_)[i]:+.{d}f} ({shapes[i] if len(pairs) == len(shapes) else '-'}) |")
    L += ["", "## Renderer check", "",
          f"Grid renders of the 24-view rig (`data/scenes_r24`, pyrender) against the Mac renders of the same rig "
          f"(`data/scenes_low`): {chk['images']} images, mean absolute difference {f2(chk['mean_abs_diff'])} levels of "
          f"255 over the whole image, background included (worst image {f2(chk['max_image_mean_abs_diff'])}); "
          f"{f2(100 * chk['pixels_off_by_more_than_8'] if chk['pixels_off_by_more_than_8'] is not None else None)}% of "
          f"pixels off by more than 8 levels (silhouette edges). Interior and silhouette split: "
          f"`docs/experiments.md`, render_grid entry."]
    out = Path(args.out)
    text = "\n".join(L) + "\n"
    if out.exists() and "<!-- interp -->" in out.read_text():
        old = out.read_text()
        keep = old[old.index("<!-- interp -->"):old.index("<!-- /interp -->") + len("<!-- /interp -->")]
        text = text.replace("<!-- interp -->\n<!-- /interp -->", keep, 1)
    out.write_text(text)
    print(f"[rig_report] -> {out}")


if __name__ == "__main__":
    main()
