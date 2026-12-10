"""In-surface colour-boundary test for Route A runs, with a control (step 2 of the plan of 10 Dec).

The question: with a hard-edged colour pattern in the photos, do mesh edges move onto the colour boundaries?
tsplus_mesh_eval.colour_boundary answers with 3D distances. The boundaries lie on the GT surface, so a vertex that only
moves towards the surface (lower Chamfer) also gets closer to them, colour or not. Here every vertex and edge sample is
first projected onto the GT surface (exact closest point), so only motion along the surface counts. The same numbers
for runs whose photos have no colour edges (the procedural texture of the same shape, same boundary curves) are the
control: the patch effect is patch minus control.

Usage:
    python scripts/colour_boundary_check.py --runs outputs/routeA2/thingi_105924/*_* outputs/routeA2/thingi_105924_patch/*_*
Writes <run>/colour_boundary.json (scripts/routeA2_report.py reads it) and prints one line per run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tsplus_mesh_eval import MOVED, NEAR_BOUNDARY, NEAR_CREASE, closest_on_gt, edge_samples, patch_boundary  # noqa: E402

from photo2mesh.eval.mesh_stats import flipped_faces  # noqa: E402
from photo2mesh.eval.protocol import unit_cube_transform  # noqa: E402
from photo2mesh.io import load_mesh  # noqa: E402


def edges_of_flipped(f: np.ndarray, e: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """For each unique edge (rows of e: sorted vertex pairs in lexicographic order, as edge_samples returns them):
    does a flipped face (flip: bool per face) touch it?"""
    fe = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)   # row j: an edge of face j % F
    nv = int(max(f.max(), e.max())) + 1
    key_e, key_f = e[:, 0].astype(np.int64) * nv + e[:, 1], fe[:, 0].astype(np.int64) * nv + fe[:, 1]
    pos = np.searchsorted(key_e, key_f)                                 # key_e ascends: e is in lexicographic order
    assert np.array_equal(key_e[pos], key_f), "a face edge is missing from e"
    out = np.zeros(len(e), bool)
    np.logical_or.at(out, pos, np.tile(flip, 3))
    return out


def in_surface(gt, bp_tree: cKDTree, v0: np.ndarray, v1: np.ndarray, f: np.ndarray, scale: float) -> dict:
    """Boundary measures on the GT-projected mesh, before (v0) and after (v1); distances in % of the object size.

    After training, the on-boundary share is also given over the edges no flipped face touches (folds piled up on a
    boundary count there only through flipped faces), with the total edge length before and after.
    """
    out = {}
    p0, _, _ = closest_on_gt(gt, v0)
    p1, _, _ = closest_on_gt(gt, v1)
    flip = flipped_faces(v0, v1, f)
    for tag, v in (("before", v0), ("after", v1)):
        es, w, e, idx = edge_samples(v, f, 0.002 / scale, return_edges=True)
        ps, _, _ = closest_on_gt(gt, es)
        d_bnd, _ = bp_tree.query(ps)                                   # projected edge sample -> nearest boundary
        d_edge, _ = cKDTree(ps).query(bp_tree.data)                    # boundary -> nearest projected edge sample
        on = d_bnd * scale < NEAR_BOUNDARY
        out[f"boundary_to_edge_mean_{tag}"] = float(d_edge.mean() * scale * 100)
        out[f"edge_length_on_boundary_{tag}"] = float(w[on].sum() / w.sum())
        out[f"edge_length_{tag}"] = float(w.sum() * scale)              # protocol units (object size 1)
        if tag == "after":
            fl = edges_of_flipped(f, e, flip)[idx]                      # sample lies on an edge of a flipped face
            out["edge_length_share_flipped_after"] = float(w[fl].sum() / w.sum())
            out["edge_length_on_boundary_after_unflipped"] = float(w[on & ~fl].sum() / w[~fl].sum()) if (~fl).any() else None
            out["on_boundary_length_share_flipped_after"] = float(w[on & fl].sum() / w[on].sum()) if on.any() else None
    d0, _ = bp_tree.query(p0)
    d1, _ = bp_tree.query(p1)
    near = d0 * scale < NEAR_CREASE
    slid = np.linalg.norm(p1 - p0, axis=1) * scale > MOVED                  # moved along the surface
    sel = near & slid
    out.update({"near_vertices": int(near.sum()), "near_slid_vertices": int(sel.sum()),
                "near_vertex_dist_before": float(d0[near].mean() * scale * 100) if near.any() else None,
                "near_vertex_dist_after": float(d1[near].mean() * scale * 100) if near.any() else None,
                "closer_share": float((d1[sel] < d0[sel]).mean()) if sel.any() else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="Route A run folders (<token dir>/<start>_<variant>)")
    ap.add_argument("--patch-cells", type=int, default=24)
    args = ap.parse_args()
    cache: dict[str, tuple] = {}
    for r in sorted(Path(x) for x in args.runs):
        if not (r / "eval.json").exists() or not (r / "tsplus_mesh.npz").exists():
            continue
        ev = json.loads((r / "eval.json").read_text())
        init = r.parent / f"init_{r.name.split('_')[0]}.npz"
        scene = ev["scene"]
        if scene not in cache:
            gt = load_mesh(Path(scene) / "gt_normalized.ply")
            cache[scene] = (gt, unit_cube_transform(gt)[1], cKDTree(patch_boundary(gt, n_cells=args.patch_cells)))
        gt, scale, tree = cache[scene]
        a, b = np.load(init), np.load(r / "tsplus_mesh.npz")
        f = a["faces"].astype(np.int64)
        assert np.array_equal(f, b["faces"].astype(np.int64)), f"{r}: faces changed"
        res = {"texture": ev.get("texture"), "init": str(init),
               **in_surface(gt, tree, a["vertices"].astype(np.float64), b["vertices"].astype(np.float64), f, scale)}
        (r / "colour_boundary.json").write_text(json.dumps(res, indent=2))
        c, u = res["closer_share"], res["edge_length_on_boundary_after_unflipped"]
        print(f"[colour_boundary_check] {r} ({res['texture']}): boundary -> edge {res['boundary_to_edge_mean_before']:.3f} -> "
              f"{res['boundary_to_edge_mean_after']:.3f}; on boundary {res['edge_length_on_boundary_before']:.3f} -> "
              f"{res['edge_length_on_boundary_after']:.3f} (unflipped edges only {'-' if u is None else f'{u:.3f}'}; "
              f"edge length x{res['edge_length_after'] / res['edge_length_before']:.2f}); closer "
              f"{'-' if c is None else f'{c:.2f}'} ({res['near_slid_vertices']} of {res['near_vertices']} near-boundary "
              "vertices slid)", flush=True)


if __name__ == "__main__":
    main()
