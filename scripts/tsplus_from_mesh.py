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

Variants of the 10 Dec plan (step 2), all in memory as well:
- --random_background (TS+'s own switch, train.py:126): a random background colour every iteration. The ground truth
  is composited with the same colour, I_bg = I_white - (1 - alpha)(1 - bg), alpha from <scene>/masks/<image>.png
  (scripts/render_views.py --masks, copied by scripts/tsplus_prep.py), by a wrapper of train.render; with the white
  background (held-out evaluation, training_report) the image is the original. Near-white triangles over the
  background then cost something.
- --vertex_freeze_until N: vertex learning rate 0 before iteration N (TS+ itself: 0 before 1000), so the colours
  settle first; a lower rate is TS+'s own --lr_triangles_points_init.
- --smooth, starting when the vertices start moving (max(1000, N)):
    disp_lap     (a) penalty (lambda/2) |U (V - V0)|^2 on the displacement, U = I - D^-1 A the umbrella operator of the
                 start mesh's edge graph: coherent motion is free, neighbours moving apart costs;
    normal_only  (b) each vertex moves only along its start normal n0 (principal axis of the area-weighted normal
                 tensor of its faces; MeshFlow meshes are not consistently wound): V = V0 + t n0, the scalar t
                 optimised by Adam (TS+'s eps and vertex learning rate) on g . n0; no sliding;
    umbrella     (c) the classic penalty (lambda/2) |U V|^2 on the positions: also shrinks and rounds the shape;
    largesteps   (d) Large Steps (Nicolet et al. 2021, package largesteps): u = (I + ls_lambda L) V with L the
                 combinatorial Laplacian (largesteps.geometry.compute_matrix), u optimised by largesteps' AdamUniform
                 at --ls_lr with TS+'s vertex decay shape (x 1/100 over 30k), V = M^-1 u by its Cholesky solver;
                 TS+'s Adam no longer moves the vertices.
    normal_lap   (e) (11 Dec plan, item 3) the (a) penalty on the normal part of the displacement only,
                 (lambda/2) |U P (V - V0)|^2 with P the per-vertex projector n0 n0^T (n0 as for (b); sign-free), and
                 its gradient projected by P as well: neighbours moving apart along the normal costs, sliding along the
                 surface is free. Meant with --fold_guard.
  (a), (c) and (e) are added to the vertex gradient by a hook, with lambda = g_rms / (kappa e): g_rms the RMS photometric
  vertex gradient over the 500 iterations before the vertices start moving, e the start mesh's median edge length,
  kappa = --smooth_kappa. So one vertex kappa e / 1.17 off its neighbours' mean (displacement for (a), position for
  (c), normal part for (e)) is pulled back as hard as the typical photometric push.
- --fold_guard kappa_f (11 Dec plan, item 3; 0 = off): from the iteration the vertices start moving, the penalty
  lambda_f sum_f max(0, fold_cos - cos theta_f) over the faces, theta_f the angle between a face's normal and its start
  normal (same winding, so the sign is defined per face), added to the vertex gradient before the optimizer step, with
  lambda_f = g_rms e / kappa_f: a face past the threshold (default 90 degrees, --fold_cos 0) pushes its vertices back
  about 1 / kappa_f times as hard as the typical photometric push. Degenerate start faces are skipped.
- --flip_every N (plan of 11 Dec, second part, item B; 0 = off): every N iterations once the vertices move, edge flips
  with the vertices fixed (photo2mesh.mesh.connectivity.flip_repair_rounds: flips that remove folds first, an edge
  whose two faces overlap along the vertices' own PCA normal axis, then flips that raise the smallest angle of pairs
  below --flip_quality_below degrees). Only the face list changes (same V, same T, same edge, boundary and
  non-manifold counts); the umbrella operator of (a)/(c)/(e) is rebuilt on the new edges. Not with --fold_guard (it
  compares each face with its start). The saved model and tsplus_mesh.npz carry the final faces.
- --tangent_smooth kappa_t (0 = off): in-surface smoothing, the tangential part of the umbrella Laplacian of V
  (lambda_t/2 |U V|^2, gradient projected off the normal axis of each vertex: the start normal, then the PCA axis of
  the last flip pass), lambda_t = g_rms / (kappa_t e) as for (a)/(c)/(e): spreads bunched vertices along the surface.
- every --curve_every iterations: PSNR and L1 of the held-out (test) views and the training views (white
  background, rendered as render.py renders a saved model: 4x supersampling, solid triangles), mean vertex displacement and faces flipped against the start, into tsplus_run.json "curve"; the
  vertices themselves into <model>/curve_vertices.npz (geometry over iterations: scripts/tsplus_mesh_eval.py).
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
    parser.add_argument("--masks_dir", default=None, help="default: <source_path>/masks (alpha of the training views)")
    parser.add_argument("--vertex_freeze_until", type=int, default=0, help="vertex lr 0 before this iteration")
    parser.add_argument("--smooth", choices=["none", "disp_lap", "normal_only", "umbrella", "largesteps", "normal_lap"],
                        default="none")
    parser.add_argument("--smooth_kappa", type=float, default=0.05, help="(a)/(c)/(e) strength, see the docstring")
    parser.add_argument("--fold_guard", type=float, default=0.0, help="fold guard kappa_f (0 = off), see the docstring")
    parser.add_argument("--fold_cos", type=float, default=0.0, help="fold guard threshold on cos theta (0 = 90 degrees)")
    parser.add_argument("--ls_lambda", type=float, default=19.0, help="Large Steps lambda in I + lambda L")
    parser.add_argument("--ls_lr", type=float, default=3e-2, help="Large Steps (AdamUniform) initial learning rate")
    parser.add_argument("--curve_every", type=int, default=500)
    parser.add_argument("--flip_every", type=int, default=0, help="edge flips every N iterations (0 = off), V fixed")
    parser.add_argument("--flip_quality_below", type=float, default=20.0,
                        help="quality flips only for face pairs whose smallest angle is below this (degrees)")
    parser.add_argument("--tangent_smooth", type=float, default=0.0, help="in-surface smoothing kappa_t (0 = off)")
    parser.set_defaults(densify_until_iter=0, start_pruning=1_000_000)
    args = parser.parse_args(sys.argv[1:])
    if args.densify_until_iter > 0 or args.start_pruning < args.iterations:
        sys.exit("Route A keeps the topology: --densify_until_iter must be 0 and --start_pruning >= --iterations")
    if args.flip_every > 0 and args.fold_guard > 0:
        sys.exit("--flip_every with --fold_guard is not supported: the guard compares each face with its start")
    move_from = max(1000, args.vertex_freeze_until)                   # first iteration the vertices may move
    import importlib.util                                             # the module alone, not the photo2mesh package
    _spec = importlib.util.spec_from_file_location("p2m_connectivity", ROOT / "src" / "photo2mesh" / "mesh" / "connectivity.py")
    conn = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(conn)
    from utils.general_utils import get_expon_lr_func

    init = np.load(args.init_mesh)

    def edge_graph(f: torch.Tensor, n_v: int):
        """Unique undirected edges (E, 2) and the umbrella operator U = I - D^-1 A (sparse) of the edge graph."""
        e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).long()
        e = torch.unique(torch.sort(e, dim=1).values, dim=0)
        ij = torch.cat([e, e.flip(1)]).T
        deg = torch.zeros(n_v, device=f.device).index_add_(0, ij[0], torch.ones(ij.shape[1], device=f.device))
        idx = torch.cat([ij, torch.arange(n_v, device=f.device).repeat(2, 1)], 1)
        val = torch.cat([-1.0 / deg[ij[0]], torch.ones(n_v, device=f.device)])
        U = torch.sparse_coo_tensor(idx, val, (n_v, n_v)).coalesce()
        return e, U, U.t().coalesce()

    def face_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Unnormalised face normals (cross product: twice the area times the unit normal)."""
        f = f.long()
        return torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)

    def start_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Per-vertex principal axis of sum_f |c_f|^-1 c_f c_f^T over its faces (sign-free, needs no consistent
        winding)."""
        c = face_normals(v, f)
        w = c.norm(dim=1, keepdim=True).clamp_min(1e-20)
        t = (c[:, :, None] * c[:, None, :] / w[:, :, None]).reshape(-1, 9)
        T = torch.zeros(v.shape[0], 9, device=v.device)
        for k in range(3):
            T.index_add_(0, f[:, k].long(), t)
        return torch.linalg.eigh(T.reshape(-1, 3, 3).double())[1][:, :, 2].float()

    def setup_vertex_terms(model) -> None:
        """Smoothing set-up on the start mesh and the vertex gradient hook (statistics, (a), (c))."""
        v0, f = STATE["vertices0"], STATE["faces0"]
        e, U, Ut = edge_graph(f, v0.shape[0])
        fn0 = face_normals(v0, f)
        STATE.update(U=U, Ut=Ut, edge_median=float((v0[e[:, 0]] - v0[e[:, 1]]).norm(dim=1).median()),
                     fn0=fn0, fold_ok=fn0.norm(dim=1) > 0, g2=[], g2_window=[], smooth_lambda=None,
                     grad_rms_calib=None, fold_lambda=None, fold_active=[], tangent_lambda=None, flip_log=[])
        if args.smooth in ("normal_only", "normal_lap") or args.tangent_smooth > 0:
            STATE["n0"] = start_normals(v0, f)
            STATE["n_cur"] = STATE["n0"]
        if args.smooth == "normal_only":                               # V = V0 + t n0, Adam on the scalar t
            t = nn.Parameter(torch.zeros(v0.shape[0], 1, device=v0.device))
            STATE.update(nt=t, nt_opt=torch.optim.Adam([t], lr=0.0, eps=1e-15))
        if args.smooth == "largesteps":
            from largesteps.geometry import compute_matrix
            from largesteps.optimize import AdamUniform
            from largesteps.parameterize import from_differential, to_differential
            M = compute_matrix(v0, f.long(), lambda_=args.ls_lambda)
            u = nn.Parameter(to_differential(M, v0).detach().clone())
            solve, solver = from_differential, "largesteps (cholespy)"
            try:
                back = float((solve(M, u.detach()) - v0).abs().max())
            except Exception as err:                                  # e.g. index dtypes of another cholespy
                print(f"[tsplus_from_mesh] cholespy solver failed ({type(err).__name__}: {err}); dense torch Cholesky")
                chol = torch.linalg.cholesky(M.to_dense().double())
                solve = lambda _M, b: torch.cholesky_solve(b.double(), chol).float()   # noqa: E731
                solver = "dense torch Cholesky of the same I + lambda L"
                back = float((solve(M, u.detach()) - v0).abs().max())
            STATE.update(ls_M=M, ls_u=u, ls_opt=AdamUniform([u], lr=args.ls_lr), ls_solve=solve, ls_solver=solver,
                         ls_roundtrip_max_err=back,
                         ls_sched=get_expon_lr_func(lr_init=args.ls_lr, lr_final=args.ls_lr / 100,
                                                    lr_delay_mult=0.01, max_steps=30_000))
            print(f"[tsplus_from_mesh] Large Steps: lambda {args.ls_lambda}, lr {args.ls_lr}, M {tuple(M.shape)} "
                  f"nnz {M._nnz():,}; solver {solver}; round trip max error {back:.2e}")

        def hook(g):
            it = STATE["iteration"]
            g2 = float(g.square().mean())
            STATE["g2_window"].append(g2)
            if move_from - 500 <= it < move_from:
                STATE["g2"].append(g2)
            lap = args.smooth in ("disp_lap", "umbrella", "normal_lap")
            tan = args.tangent_smooth > 0
            if it < move_from or not (lap or tan or args.fold_guard > 0):
                return None
            if STATE["grad_rms_calib"] is None:                       # first moving iteration: calibrate
                STATE["grad_rms_calib"] = float(np.sqrt(np.mean(STATE["g2"])))
                e = STATE["edge_median"]
                if lap:
                    STATE["smooth_lambda"] = STATE["grad_rms_calib"] / (args.smooth_kappa * e)
                    print(f"[tsplus_from_mesh] {args.smooth}: g_rms {STATE['grad_rms_calib']:.3e} over "
                          f"{len(STATE['g2'])} iterations, edge {e:.4g}, kappa {args.smooth_kappa}"
                          f" -> lambda {STATE['smooth_lambda']:.4g}")
                if tan:
                    STATE["tangent_lambda"] = STATE["grad_rms_calib"] / (args.tangent_smooth * e)
                    print(f"[tsplus_from_mesh] in-surface smoothing: kappa_t {args.tangent_smooth} -> lambda_t "
                          f"{STATE['tangent_lambda']:.4g}")
                if args.fold_guard > 0:                               # applied in vertex_step (no autograd in here)
                    STATE["fold_lambda"] = STATE["grad_rms_calib"] * e / args.fold_guard
                    print(f"[tsplus_from_mesh] fold guard: cos threshold {args.fold_cos}, kappa_f {args.fold_guard}"
                          f" -> lambda_f {STATE['fold_lambda']:.4g}")
            if not (lap or tan):
                return None
            out = g
            if args.smooth == "normal_lap":
                n = STATE["n0"]
                d = ((model.vertices.detach() - v0) * n).sum(1, keepdim=True) * n
                h = torch.sparse.mm(STATE["Ut"], torch.sparse.mm(STATE["U"], d))
                out = out + STATE["smooth_lambda"] * (h * n).sum(1, keepdim=True) * n   # sliding stays free
            elif lap:
                d = model.vertices.detach() - (v0 if args.smooth == "disp_lap" else 0)
                out = out + STATE["smooth_lambda"] * torch.sparse.mm(STATE["Ut"], torch.sparse.mm(STATE["U"], d))
            if tan:                                                   # in-surface part of the umbrella Laplacian of V
                n = STATE["n_cur"]
                h = torch.sparse.mm(STATE["Ut"], torch.sparse.mm(STATE["U"], model.vertices.detach()))
                out = out + STATE["tangent_lambda"] * (h - (h * n).sum(1, keepdim=True) * n)
            return out
        model.vertices.register_hook(hook)

    def fold_grad(v: torch.Tensor) -> torch.Tensor:
        """Gradient of sum_f max(0, fold_cos - cos theta_f) over the non-degenerate start faces (see --fold_guard)."""
        with torch.enable_grad():
            x = v.detach().requires_grad_(True)
            fn, fn0 = face_normals(x, STATE["faces0"]), STATE["fn0"]
            cos = (fn * fn0).sum(1) / (fn.norm(dim=1) * fn0.norm(dim=1)).clamp_min(1e-30)
            over = torch.relu(args.fold_cos - cos)[STATE["fold_ok"]]
            STATE["fold_active"].append(int((over > 0).sum()))
            return torch.autograd.grad(over.sum(), x)[0]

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
        STATE.update(model=self, V0=n_v, T0=n_t, faces0=f.clone(), vertices0=v.detach().clone(), iteration=0)
        setup_vertex_terms(self)
        print(f"[tsplus_from_mesh] start mesh: {n_v:,} vertices, {n_t:,} triangles (Delaunay init replaced); "
              f"median edge {STATE['edge_median']:.4g}")

    def guard_prune_triangles(self, mask):                             # replaces prune_triangles: count, keep all
        STATE["prune_triangles_calls"].append(int((~mask).sum()))
        STATE["cleanup_mask"] = (~mask).detach().cpu().numpy()

    def guard_prune_vertices(self, vertex_mask):                       # replaces _prune_vertices: count, keep all
        STATE["prune_vertices_calls"].append(int((~vertex_mask).sum()))

    TriangleModel.create_from_pcd = mesh_init
    TriangleModel.prune_triangles = guard_prune_triangles
    TriangleModel._prune_vertices = guard_prune_vertices

    update_lr = TriangleModel.update_learning_rate

    def flip_pass(model, iteration: int) -> None:
        """--flip_every: edge flips over the current vertices (fixed); the faces and the umbrella operator change."""
        t0 = time.time()
        with torch.no_grad():
            v = model.vertices.detach().double().cpu().numpy()
            f = model._triangle_indices.long().cpu().numpy()
            ax = conn.pca_axes(v)
            f2, info = conn.flip_repair_rounds(v, f, ax, quality_below=np.deg2rad(args.flip_quality_below))
            if info["flips"]:
                ft = torch.tensor(f2, dtype=torch.int32, device="cuda").contiguous()
                model._triangle_indices = ft
                _, U, Ut = edge_graph(ft, v.shape[0])
                STATE.update(U=U, Ut=Ut)
            if args.tangent_smooth > 0:
                STATE["n_cur"] = torch.tensor(ax, dtype=torch.float32, device="cuda")
        STATE["flip_log"].append({"iteration": iteration, "flips": info["flips"], "folds_before": info["folds_before"],
                                  "folds_after": info["folds_after"], "seconds": time.time() - t0})

    def update_lr_freeze(self, iteration):                           # called first in every iteration (train.py:108)
        STATE["iteration"] = iteration
        if args.flip_every > 0 and iteration >= move_from and iteration % args.flip_every == 0:
            flip_pass(self, iteration)
        lr = update_lr(self, iteration)
        if iteration < args.vertex_freeze_until:
            for g in self.optimizer.param_groups:
                if g["name"] == "vertices":
                    g["lr"] = lr = 0.0
        return lr

    TriangleModel.update_learning_rate = update_lr_freeze
    setup = TriangleModel.training_setup

    def setup_with_step(self, *a, **k):                               # wraps the optimizer's step for (b) and (d)
        setup(self, *a, **k)
        step = self.optimizer.step

        def vertex_step(*sa, **sk):
            v = self.vertices
            if STATE["fold_lambda"] is not None and v.grad is not None and STATE["iteration"] >= move_from:
                v.grad = v.grad + STATE["fold_lambda"] * fold_grad(v)
            if args.smooth == "largesteps":
                g, v.grad = v.grad, None                              # TS+'s Adam skips the vertices
                out = step(*sa, **sk)
                if g is not None and STATE["iteration"] >= move_from:
                    with torch.no_grad():
                        u, M, solve = STATE["ls_u"], STATE["ls_M"], STATE["ls_solve"]
                        u.grad = solve(M, g.contiguous())             # dL/du = M^-T dL/dV, M symmetric
                        for grp in STATE["ls_opt"].param_groups:
                            grp["lr"] = STATE["ls_sched"](STATE["iteration"])
                        STATE["ls_opt"].step()
                        v.data.copy_(solve(M, u.detach()))
                return out
            if args.smooth == "normal_only":
                # Adam on a scalar offset t along the start normal n0, stepped every iteration at TS+'s vertex lr
                # (0 before 1,000 and during the freeze), so its moments build up as TS+'s vertex Adam's do.
                # Projecting Adam's 3D step onto n0 instead (first version) lets a consistent tangential gradient
                # drive the vertex along n0: Adam scales each coordinate on its own (smoke test 43643607: 0.96 move).
                g, v.grad = v.grad, None                              # TS+'s Adam skips the vertices
                out = step(*sa, **sk)
                if g is not None:
                    lr = next(grp["lr"] for grp in self.optimizer.param_groups if grp["name"] == "vertices")
                    with torch.no_grad():
                        n, t = STATE["n0"], STATE["nt"]
                        t.grad = (g * n).sum(1, keepdim=True)
                        for grp in STATE["nt_opt"].param_groups:
                            grp["lr"] = lr
                        STATE["nt_opt"].step()
                        v.data.copy_(STATE["vertices0"] + t.detach() * n)
                return out
            return step(*sa, **sk)
        self.optimizer.step = vertex_step

    TriangleModel.training_setup = setup_with_step

    blender = dataset_readers.sceneLoadTypeCallbacks["Blender"]

    def blender_with_normals(path, white_background, eval, extension=".png"):
        info = blender(path, white_background, eval, extension)
        ndir = Path(args.normals_dir) if args.normals_dir else Path(path) / "normals"

        def attach(cam):                                                # as dataset_readers.py:137-140
            n = np.array(Image.open(ndir / f"{cam.image_name}.png").convert("RGB")).astype(np.float32) / 255.0
            return cam._replace(normal_map=n * 2.0 - 1.0)
        return info._replace(train_cameras=[attach(c) for c in info.train_cameras])

    dataset_readers.sceneLoadTypeCallbacks["Blender"] = blender_with_normals

    masks_dir = Path(args.masks_dir) if args.masks_dir else Path(args.source_path) / "masks"
    base_render = train.render

    def render_composited(cam, pc, pipe, bg, *a, **k):              # GT composited on the background in use
        if not hasattr(cam, "_white"):
            cam._white = cam.original_image
            mp = masks_dir / f"{cam.image_name}.png"
            cam._alpha = (torch.tensor(np.array(Image.open(mp).convert("L")), dtype=torch.float32,
                                       device=cam._white.device)[None] / 255.0) if mp.exists() else None
        if cam._alpha is None or bool((bg == 1).all()):
            cam.original_image = cam._white
        else:
            cam.original_image = cam._white - (1 - cam._alpha) * (1 - bg.to(cam._white.device)[:, None, None])
        return base_render(cam, pc, pipe, bg, *a, **k)

    train.render = render_composited                                  # looked up at call time in train.training
    base_report = train.training_report
    STATE["curve"] = []

    @torch.no_grad()
    def curve_point(iteration, scene, render_fn, render_args):
        """Rendered as TS+'s render.py renders a saved model: triangles.scaling = 4 (4x supersampling, area-pooled;
        render.py:49) and opacity_floor = 0.9999 (load_parameters, scene/triangle_model.py:136: solid triangles).
        Training renders at scaling 1 until 20k (2 until 25k, then 4; train.py:100-103) and with an opacity floor of 0
        until 5k that ramps to 0.9999 at 24k (train.py:255-261), so before 24k the trained state is a semi-transparent
        soup and not the mesh render.py scores. Each point is the held-out PSNR the solid mesh would get if training
        stopped there; the last one is render.py's number. Setting the floor attribute changes only the activation,
        not the stored logits, so training is unaffected. The as-trained value: test_psnr_train_state."""
        pipe, bg = render_args
        row = {"iteration": iteration - 1 if iteration == 1 else iteration}   # at iteration 1: the start state
        tri = scene.triangles
        train_scaling, train_floor = tri.scaling, tri.opacity_floor

        def psnr_l1(cams, scaling, floor):
            tri.scaling, tri.opacity_floor = scaling, floor
            ps, l1 = [], []
            for cam in cams:
                img = torch.clamp(render_fn(cam, tri, pipe, bg)["render"], 0.0, 1.0)
                gt = torch.clamp(cam.original_image.to("cuda"), 0.0, 1.0)
                ps.append(float(-10 * torch.log10(((img - gt) ** 2).mean())))   # whole image, as TS+'s metrics.py
                l1.append(float((img - gt).abs().mean()))
            return float(np.mean(ps)), float(np.mean(l1))

        try:
            with torch.no_grad():
                for name, cams in (("test", scene.getTestCameras()), ("train", scene.getTrainCameras())):
                    row[f"{name}_psnr"], row[f"{name}_l1"] = psnr_l1(cams, 4, 0.9999)
                row["test_psnr_train_state"] = psnr_l1(scene.getTestCameras(), train_scaling, train_floor)[0]
        finally:
            tri.scaling, tri.opacity_floor = train_scaling, train_floor
        row["train_scaling"], row["opacity_floor"] = train_scaling, float(train_floor)
        v = scene.triangles.vertices.detach()
        fn = face_normals(v, STATE["faces0"])
        ok = (fn.norm(dim=1) > 0) & (STATE["fn0"].norm(dim=1) > 0)
        row["disp_mean"] = float((v - STATE["vertices0"]).norm(dim=1).mean())
        row["flipped_frac"] = float(((fn * STATE["fn0"]).sum(1) < 0)[ok].float().mean()) if args.flip_every == 0 else None
        vn = v.double().cpu().numpy()
        row["fold_edge_share_pca"] = conn.edge_folds(vn, scene.triangles._triangle_indices.long().cpu().numpy(),
                                                     axis_vertex=conn.pca_axes(vn))["fold_edge_share"]
        w = STATE["g2_window"]
        row["grad_rms"] = float(np.sqrt(np.mean(w))) if w else None
        STATE["g2_window"] = []
        STATE["curve"].append(row)
        STATE.setdefault("snapshots", []).append(v.cpu().numpy().astype(np.float32))   # for geometry over iterations

    def report_with_curve(tb_writer, iteration, pixel_loss, loss, loss_fn, elapsed, testing_iterations, scene,
                          render_fn, render_args):
        base_report(tb_writer, iteration, pixel_loss, loss, loss_fn, elapsed, testing_iterations, scene,
                    render_fn, render_args)
        if iteration == 1 or iteration % args.curve_every == 0:
            curve_point(iteration, scene, render_fn, render_args)

    train.training_report = report_with_curve
    if args.random_background:
        missing = [p for p in json.loads((Path(args.source_path) / "transforms_train.json").read_text())["frames"]
                   if not (masks_dir / f"{Path(p['file_path']).name}.png").exists()]
        if missing:
            sys.exit(f"--random_background needs the alpha of every training view: {len(missing)} missing in {masks_dir}")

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
    ok = v1.shape[0] == STATE["V0"] and faces.shape[0] == STATE["T0"] and (same_faces or args.flip_every > 0)
    moved = float((v1 - STATE["vertices0"]).norm(dim=1).max())
    frozen = args.lr_triangles_points_init == 0
    rgb = SH2RGB(m._features_dc.detach()[:, 0, :]).clamp(0, 1)
    model = Path(args.model_path)
    if STATE.get("snapshots"):                                        # vertices at every curve point
        np.savez_compressed(model / "curve_vertices.npz", vertices=np.stack(STATE["snapshots"]),
                            iterations=np.array([r["iteration"] for r in STATE["curve"]]))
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
           "random_background": bool(ops.random_background), "vertex_freeze_until": args.vertex_freeze_until,
           "vertices_move_from": move_from, "smooth": args.smooth, "smooth_kappa": args.smooth_kappa,
           "smooth_lambda": STATE["smooth_lambda"], "grad_rms_calib": STATE["grad_rms_calib"],
           "edge_median": STATE["edge_median"], "ls_lambda": args.ls_lambda if args.smooth == "largesteps" else None,
           "ls_lr": args.ls_lr if args.smooth == "largesteps" else None,
           "ls_roundtrip_max_err": STATE.get("ls_roundtrip_max_err"), "ls_solver": STATE.get("ls_solver"),
           "fold_guard": args.fold_guard, "fold_cos": args.fold_cos, "fold_lambda": STATE["fold_lambda"],
           "fold_active_faces_mean": float(np.mean(STATE["fold_active"])) if STATE["fold_active"] else None,
           "fold_active_faces_last": STATE["fold_active"][-1] if STATE["fold_active"] else None,
           "flip_every": args.flip_every, "flip_quality_below": args.flip_quality_below,
           "flip_passes": len(STATE["flip_log"]), "flips_total": sum(r["flips"] for r in STATE["flip_log"]),
           "flip_seconds": sum(r["seconds"] for r in STATE["flip_log"]), "flip_log": STATE["flip_log"],
           "tangent_smooth": args.tangent_smooth, "tangent_lambda": STATE["tangent_lambda"],
           "curve": STATE["curve"],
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
