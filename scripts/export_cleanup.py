"""Clean-up before export as a Route A variant (11 Dec plan, item 5): "a5 + clean-up" (and "c5 + clean-up").

photo2mesh.mesh.cleanup.export_cleanup on a run's final mesh: zero-area faces (under 1e-4 x the median face area) and
pieces under 1% of the remaining area are dropped. c5's lead over a5 on whole-image PSNR from TSDF starts came from
collapsing the start mesh's floaters (10 Dec: other pieces' area x0.00 for c5, x0.39-0.91 for a5); this removes them
from a5 explicitly, so the two forms can be compared without that effect.

Usage:
    python scripts/export_cleanup.py prepare --runs outputs/routeA2/*/*_a5    # p2m env, CPU
        -> <run>/cleanup.json (what went; protocol v1 scores of the cleaned final mesh; flipped faces among the kept)
           and <run>/clean/ (a TS+ model dir with only the kept triangles, for TS+'s render.py + metrics.py)
    (render: slurm/cleanup_render.sbatch)
    python scripts/export_cleanup.py score --runs ...      # adds held-out PSNR, SSIM, LPIPS and PSNR on the object
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))

from photo2mesh.eval.mesh_stats import flipped_faces  # noqa: E402
from photo2mesh.eval.protocol import score_mesh  # noqa: E402
from photo2mesh.io import load_mesh  # noqa: E402
from photo2mesh.mesh.cleanup import export_cleanup  # noqa: E402

KEYS = ("CD", "F1@0.01", "NC")


def prepare(run: Path) -> dict:
    import torch
    ev = json.loads((run / "eval.json").read_text())
    a, b = np.load(ev["init"]), np.load(run / "tsplus_mesh.npz")
    v0, v1, f = a["vertices"].astype(np.float64), b["vertices"].astype(np.float64), b["faces"].astype(np.int64)
    keep, info = export_cleanup(v1, f)
    gt = load_mesh(Path(ev["scene"]) / "gt_normalized.ply")
    sc = score_mesh(trimesh.Trimesh(v1, f[keep], process=False), gt)
    flip = flipped_faces(v0, v1, f)
    out = {**info, **{f"{k}_clean": sc[k] for k in KEYS}, "flipped_kept": float(flip[keep].mean()),
           "flipped_removed": float(flip[~keep].mean()) if (~keep).any() else None}
    it = sorted((run / "point_cloud").glob("iteration_*"), key=lambda p: int(p.name.split("_")[1]))[-1]
    state = torch.load(it / "point_cloud_state_dict.pt", map_location="cpu", weights_only=False)
    assert np.array_equal(state["_triangle_indices"].numpy().astype(np.int64), f), f"{run}: saved triangles differ"
    k = torch.from_numpy(keep)
    for key in ("_triangle_indices", "importance_score", "image_size"):
        state[key] = state[key][k]
    clean = run / "clean"
    if clean.exists():
        shutil.rmtree(clean)
    (clean / "point_cloud" / it.name).mkdir(parents=True)
    for name in ("cfg_args", "cameras.json"):
        shutil.copy(run / name, clean / name)
    torch.save(state, clean / "point_cloud" / it.name / "point_cloud_state_dict.pt")
    np.save(run / "cleanup_keep.npy", keep)
    (run / "cleanup.json").write_text(json.dumps(out, indent=2))
    print(f"[export_cleanup] {run}: kept {info['kept']:,} of {info['faces']:,} faces ({info['zero_area_removed']} zero-area, "
          f"{info['pieces_removed']} of {info['pieces']} pieces = {info['piece_faces_removed']} faces; area "
          f"{100 * info['area_removed_share']:.2f}%); Chamfer {ev['after']['CD']:.3f} -> {sc['CD']:.3f}", flush=True)
    return out


def score(run: Path) -> dict:
    from routeA2_report import silhouette_split
    out = json.loads((run / "cleanup.json").read_text())
    res = run / "clean" / "results.json"
    if res.exists():
        r = next(iter(json.loads(res.read_text()).values()))
        out.update({"PSNR_clean": r.get("PSNR"), "SSIM_clean": r.get("SSIM"), "LPIPS_clean": r.get("LPIPS")})
    ev = json.loads((run / "eval.json").read_text())
    shape = run.parent.name
    patch = shape.endswith("_patch")
    masks = Path("data/scenes_heldout") / (shape[:-6] if patch else shape) / ("images_patch_masks" if patch else "images_tex_masks")
    sp = silhouette_split(run / "clean", run.parent / "scene", masks)
    out.update({f"{k}_clean": v for k, v in sp.items()})
    sp0 = silhouette_split(run, run.parent / "scene", masks)
    out.update({f"{k}_orig": v for k, v in sp0.items()})
    out["PSNR_orig"] = ev.get("PSNR")
    (run / "cleanup.json").write_text(json.dumps(out, indent=2))
    print(f"[export_cleanup] {run}: PSNR {ev.get('PSNR')} -> {out.get('PSNR_clean')}; on the object "
          f"{sp0.get('PSNR_fg')} -> {sp.get('PSNR_fg')}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["prepare", "score"])
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    for r in sorted(Path(x) for x in args.runs):
        if not (r / "tsplus_mesh.npz").exists() or not (r / "eval.json").exists():
            print(f"[export_cleanup] {r}: not a finished run, skipped")
            continue
        (prepare if args.mode == "prepare" else score)(r)


if __name__ == "__main__":
    main()
