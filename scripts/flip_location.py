"""Where are a Route A run's flipped faces: on the main surface or in the small pieces (floaters) of the start mesh?

The flipped-face share of scripts/tsplus_mesh_eval.py counts faces. A smoothing term that shrinks a floater to a point
flips about half of its faces on the way, with no area left to see. This splits the count by connected piece of the
start mesh (pieces = faces joined through shared vertices; main = the piece with most faces) and weights it by area.

Usage:
    python scripts/flip_location.py --root outputs/routeA2 --shapes thingi_105924 thingi_77949 --variants a5 c5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def face_pieces(f: np.ndarray, n_vertices: int) -> np.ndarray:
    """Connected-piece label of every face (faces sharing a vertex are joined)."""
    nf = len(f)
    a = coo_matrix((np.ones(3 * nf), (np.repeat(np.arange(nf), 3), f.ravel() + nf)),
                   shape=(nf + n_vertices, nf + n_vertices))
    return connected_components(a, directed=False)[1][:nf]


def raw_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Unnormalised face normals (length = twice the face area)."""
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def flip_location(v0: np.ndarray, v1: np.ndarray, f: np.ndarray) -> dict:
    """Flipped share of all faces, of the main piece's and of the other pieces' faces; flipped share of the area after;
    other pieces' area after over before."""
    lab = face_pieces(f, len(v0))
    main = lab == np.bincount(lab).argmax()
    n0, n1 = raw_normals(v0, f), raw_normals(v1, f)
    flip = (n0 * n1).sum(1) < 0
    a0, a1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    return {"pieces": int(len(np.unique(lab))), "main_face_share": float(main.mean()),
            "flipped": float(flip.mean()), "flipped_main": float(flip[main].mean()),
            "flipped_other": float(flip[~main].mean()) if (~main).any() else None,
            "flipped_area_after": float(a1[flip].sum() / a1.sum()),
            "other_area_ratio": float(a1[~main].sum() / a0[~main].sum()) if (~main).any() else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="outputs/routeA2")
    ap.add_argument("--shapes", nargs="+", required=True, help="token folders under --root, e.g. thingi_77949")
    ap.add_argument("--start", default="tsdf", help="start mesh: tsdf or gtref")
    ap.add_argument("--variants", nargs="+", default=["a5", "c05", "c5", "E2bgslow"])
    args = ap.parse_args()
    root = Path(args.root)
    for s in args.shapes:
        init = np.load(root / s / f"init_{args.start}.npz")
        f, v0 = init["faces"].astype(np.int64), init["vertices"].astype(np.float64)
        print(f"{s} ({args.start} start): {len(np.unique(face_pieces(f, len(v0))))} pieces")
        for var in args.variants:
            run = root / s / f"{args.start}_{var}" / "tsplus_mesh.npz"
            if not run.exists():
                continue
            r = flip_location(v0, np.load(run)["vertices"].astype(np.float64), f)
            other = "-" if r["flipped_other"] is None else f"{r['flipped_other']:.1%}"
            area = "-" if r["other_area_ratio"] is None else f"x{r['other_area_ratio']:.2f}"
            print(f"  {var}: flipped {r['flipped']:.1%} (main piece {r['flipped_main']:.1%}, other pieces {other}); "
                  f"flipped share of the area after {r['flipped_area_after']:.1%}; other pieces' area {area}")


if __name__ == "__main__":
    main()
