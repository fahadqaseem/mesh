"""Smoke test for a GPU node: torch + CUDA, VGGT-1B (local ckpt) on example photos, MeshFlow (local ckpt) on a sphere.

Usage (in a GPU job, see slurm/check_gpu.sbatch):
    python scripts/check_gpu.py --out outputs/_check_gpu
Writes <out>/check.json (versions, timings, peak GPU memory) and <out>/sphere_meshflow.obj.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default="third_party/vggt/examples/kitchen/images")
    ap.add_argument("--n-views", type=int, default=8)
    args = ap.parse_args()
    import open3d
    import torch

    from photo2mesh.device import pick_device
    from photo2mesh.io import save_points_ply
    from photo2mesh.mesh.meshflow_cvpr import MeshFlowCVPR
    from photo2mesh.points.vggt_points import list_images, run_vggt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    rep = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "open3d": open3d.__version__,
           "device": dev, "gpu": torch.cuda.get_device_name(0)}

    for dtype in ("fp32", "bf16"):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        pred = run_vggt(list_images(args.images)[:args.n_views], dtype=dtype)
        rep[f"vggt_{dtype}"] = {"s": time.time() - t0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                                "depth_shape": list(pred["depth"].shape),
                                "conf_mean": float(pred["conf"].mean())}
        del pred
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    p = rng.normal(size=(20000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    save_points_ply(out / "sphere.ply", p.astype(np.float32), normals=p.astype(np.float32))
    torch.cuda.reset_peak_memory_stats()
    mf = MeshFlowCVPR(dtype="fp32")
    t0 = time.time()
    mesh = mf.run(out / "sphere.ply", out / "sphere_meshflow.obj", seed=42)
    r = np.linalg.norm(mesh.vertices, axis=1)
    rep["meshflow_fp32"] = {"s": time.time() - t0, **mf.last_timing, "V": len(mesh.vertices), "F": len(mesh.faces),
                            "radius_mean": float(r.mean()), "radius_std": float(r.std()),
                            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    (out / "check.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
