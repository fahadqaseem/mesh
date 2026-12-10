"""Train Triangle Splatting+ from a fixed MeshFlow mesh (Route A): same vertices and faces at the start and at the end.

Usage (tsplus env, GPU; PYTHONPATH must include .envs/tsplus-build/pkg, TORCH_HOME=ckpt/torch_home):
    python scripts/tsplus_from_mesh.py -s <scene folder> -m <model dir> --init_mesh <start.npz> --eval -w \
        [--lr_triangles_points_init 0]   # E1: frozen vertices (colour and opacity only)
Every other flag is TS+'s own (train.py), with two defaults changed so the topology stays fixed:
--densify_until_iter 0 (no 1-to-4 splits) and --start_pruning 1000000 (no periodic pruning). Overriding them is refused.

Design: docs/ts_plus_meshflow_adapter.md. third_party/triangle-splatting2 (fcde03d) is not edited; this runner imports
its train.py and changes, in memory, before train.training() runs:
1. TriangleModel.create_from_pcd (scene/triangle_model.py:223-276, called at scene/__init__.py:95) -> load the start
   mesh: vertices, faces (MeshFlow's winding) and per-vertex colours (SH DC via TS+'s RGB2SH; higher SH bands 0), with
   the original opacity and sigma set-up. The loader's points3d.ply is ignored.
2. TriangleModel.prune_triangles and _prune_vertices -> guards that only count what TS+ would delete. With the two
   flags above, the only remaining deletion is the hard-coded final clean-up (train.py:274-285: triangles whose
   maximum blending weight over the training views is <= 0.5); its would-delete mask is saved.
3. sceneLoadTypeCallbacks["Blender"] -> the same reader plus our Metric3D normal maps (<scene>/normals/<image>.png,
   scripts/tsplus_normals.py) on the training cameras; train.py:140 needs them, the Blender reader leaves them None.
   The reader's image conversion is first fixed for Pillow 12 (scripts/tsplus_compat.py).
Then train.lpips_fn is set (training_report reads it as a module global, train.py:349) and train.training() runs.
At the end it checks that V and T are unchanged and the face array is identical, saves <model>/tsplus_mesh.npz
(vertices, faces, RGB from the SH DC term, opacity) and <model>/tsplus_run.json; exit code 3 if the topology changed.
"""
from __future__ import annotations

import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TSPLUS = ROOT / "third_party" / "triangle-splatting2"
sys.path.insert(0, str(TSPLUS))

STATE: dict = {"model": None, "prune_triangles_calls": [], "prune_vertices_calls": [], "cleanup_mask": None}


def main() -> None:
    import numpy as np
    import torch
    from PIL import Image
    from torch import nn

    import lpips
    import train                                                     # TS+ train.py (its __main__ block does not run)
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from scene import dataset_readers
    from scene.triangle_model import TriangleModel
    from utils.general_utils import inverse_sigmoid, safe_state
    from utils.sh_utils import RGB2SH, SH2RGB

    from tsplus_compat import patch_blender_reader                    # Pillow 12 vs TS+'s Blender reader
    patch_blender_reader()

    parser = ArgumentParser(description="TS+ from a fixed mesh")
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--init_mesh", required=True, help=".npz from scripts/tsplus_prep.py")
    parser.add_argument("--normals_dir", default=None, help="default: <source_path>/normals")
    parser.set_defaults(densify_until_iter=0, start_pruning=1_000_000)
    args = parser.parse_args(sys.argv[1:])
    if args.densify_until_iter > 0 or args.start_pruning < args.iterations:
        sys.exit("Route A keeps the topology: --densify_until_iter must be 0 and --start_pruning >= --iterations")

    init = np.load(args.init_mesh)

    def mesh_init(self, pcd, opacity, set_sigma):                       # replaces create_from_pcd
        v = torch.tensor(init["vertices"], dtype=torch.float32, device="cuda")
        f = torch.tensor(init["faces"], dtype=torch.int32, device="cuda").contiguous()
        rgb = torch.tensor(init["colors"], dtype=torch.float32, device="cuda")
        n_v, n_t = v.shape[0], f.shape[0]
        features = torch.zeros((n_v, 3, (self.max_sh_degree + 1) ** 2), dtype=torch.float32, device="cuda")
        features[:, :3, 0] = RGB2SH(rgb)
        self.vertices = nn.Parameter(v.requires_grad_(True))
        self._triangle_indices = f
        w = inverse_sigmoid(opacity * torch.ones((n_v, 1), dtype=torch.float, device="cuda"))
        self.vertex_weight = nn.Parameter(w.requires_grad_(True))
        self._sigma = self.inverse_exponential_activation(set_sigma)
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self.image_size = torch.zeros((n_t,), dtype=torch.float, device="cuda")
        self.importance_score = torch.zeros((n_t,), dtype=torch.float, device="cuda")
        STATE.update(model=self, V0=n_v, T0=n_t, faces0=f.clone(), vertices0=v.detach().clone())
        print(f"[tsplus_from_mesh] start mesh: {n_v:,} vertices, {n_t:,} triangles (Delaunay init replaced)")

    def guard_prune_triangles(self, mask):                             # replaces prune_triangles: count, keep all
        STATE["prune_triangles_calls"].append(int((~mask).sum()))
        STATE["cleanup_mask"] = (~mask).detach().cpu().numpy()

    def guard_prune_vertices(self, vertex_mask):                       # replaces _prune_vertices: count, keep all
        STATE["prune_vertices_calls"].append(int((~vertex_mask).sum()))

    TriangleModel.create_from_pcd = mesh_init
    TriangleModel.prune_triangles = guard_prune_triangles
    TriangleModel._prune_vertices = guard_prune_vertices

    blender = dataset_readers.sceneLoadTypeCallbacks["Blender"]

    def blender_with_normals(path, white_background, eval, extension=".png"):
        info = blender(path, white_background, eval, extension)
        ndir = Path(args.normals_dir) if args.normals_dir else Path(path) / "normals"

        def attach(cam):                                                # as dataset_readers.py:137-140
            n = np.array(Image.open(ndir / f"{cam.image_name}.png").convert("RGB")).astype(np.float32) / 255.0
            return cam._replace(normal_map=n * 2.0 - 1.0)
        return info._replace(train_cameras=[attach(c) for c in info.train_cameras])

    dataset_readers.sceneLoadTypeCallbacks["Blender"] = blender_with_normals

    print("Optimizing " + args.model_path)
    train.lpips_fn = lpips.LPIPS(net="vgg").to(device="cuda")
    safe_state(args.quiet)
    lps, ops, pps = lp.extract(args), op.extract(args), pp.extract(args)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train.training(lps, ops, pps, args.test_iterations, None, args.debug_from)
    torch.cuda.synchronize()
    train_s = time.time() - t0

    m = STATE["model"]
    faces = m._triangle_indices.to(torch.int32)
    v1 = m.vertices.detach()
    same_faces = bool(faces.shape == STATE["faces0"].shape and torch.equal(faces, STATE["faces0"]))
    ok = v1.shape[0] == STATE["V0"] and faces.shape[0] == STATE["T0"] and same_faces
    moved = float((v1 - STATE["vertices0"]).norm(dim=1).max())
    frozen = args.lr_triangles_points_init == 0
    rgb = SH2RGB(m._features_dc.detach()[:, 0, :]).clamp(0, 1)
    model = Path(args.model_path)
    np.savez(model / "tsplus_mesh.npz", vertices=v1.cpu().numpy(), faces=faces.cpu().numpy(),
             colors=rgb.cpu().numpy(), opacity=m.get_vertex_weight.detach().cpu().numpy()[:, 0])
    if STATE["cleanup_mask"] is not None:
        np.save(model / "cleanup_would_delete.npy", STATE["cleanup_mask"])
    pt, pv = STATE["prune_triangles_calls"], STATE["prune_vertices_calls"]
    run = {"init_mesh": args.init_mesh, "source_path": lps.source_path, "iterations": ops.iterations,
           "densify_until_iter": ops.densify_until_iter, "start_pruning": ops.start_pruning,
           "lr_triangles_points_init": ops.lr_triangles_points_init, "set_weight": ops.set_weight,
           "white_background": lps.white_background, "eval": lps.eval,
           "V0": STATE["V0"], "T0": STATE["T0"], "V1": int(v1.shape[0]), "T1": int(faces.shape[0]),
           "faces_identical": same_faces, "topology_unchanged": bool(ok), "max_vertex_move": moved,
           "frozen_vertices_unchanged": (moved == 0.0) if frozen else None,
           "prune_triangles_calls": len(pt), "cleanup_would_delete": pt[-1] if pt else None,
           "periodic_prune_would_delete_max": max(pt[:-1]) if len(pt) > 1 else 0,
           "prune_vertices_calls": len(pv), "prune_vertices_would_delete_max": max(pv) if pv else 0,
           "final_opacity_min": float(m.get_vertex_weight.min()), "final_opacity_mean": float(m.get_vertex_weight.mean()),
           "train_s": train_s, "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
           "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    (model / "tsplus_run.json").write_text(json.dumps(run, indent=2))
    print(f"[tsplus_from_mesh] V {run['V0']} -> {run['V1']}, T {run['T0']} -> {run['T1']}, faces identical "
          f"{same_faces}; max vertex move {moved:.4g}; final clean-up would delete {run['cleanup_would_delete']}; "
          f"{train_s / 60:.1f} min, peak {run['gpu_peak_reserved_gib']:.2f} GiB reserved")
    if not ok or (frozen and moved != 0.0):
        sys.exit(3)


if __name__ == "__main__":
    main()
