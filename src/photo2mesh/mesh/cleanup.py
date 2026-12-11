"""Clean-up of a mesh before export (11 Dec plan, item 5): zero-area faces and tiny pieces.

Route A keeps the start mesh's faces fixed, so floaters of the TSDF start (small disconnected pieces) stay in the
result: (c) collapses them to nothing, (a) keeps them. This drops them explicitly, with the rule the TSDF fusion already
uses for its own pieces (points.tsdf.min_part: pieces under 1% of the area go).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def face_areas(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Triangle areas."""
    v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def face_pieces(f: np.ndarray, n_vertices: int) -> np.ndarray:
    """Piece label of every face: faces joined through shared vertices (a bipartite face-vertex graph)."""
    f = np.asarray(f, np.int64)
    nf = len(f)
    rows = np.repeat(np.arange(nf), 3)
    cols = nf + f.ravel()
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nf + n_vertices, nf + n_vertices))
    _, lab = connected_components(g, directed=False)
    _, lab_f = np.unique(lab[:nf], return_inverse=True)
    return lab_f.ravel()


def export_cleanup(v: np.ndarray, f: np.ndarray, zero_rel: float = 1e-4, min_piece: float = 0.01) -> tuple[np.ndarray, dict]:
    """Faces to keep, and what went.

    1. zero-area faces: area below zero_rel x the median face area (collapsed or needle faces);
    2. tiny pieces: among the remaining faces, pieces (joined through shared vertices) with less than min_piece of the
       remaining area.
    Returns (keep: bool per face, info). Vertices are left alone (unused ones are harmless; drop them on export).
    """
    f = np.asarray(f, np.int64)
    a = face_areas(v, f)
    med = float(np.median(a)) if len(a) else 0.0
    keep = a >= zero_rel * med
    n_zero = int((~keep).sum())
    lab = face_pieces(f[keep], len(v))
    area_k = a[keep]
    piece_area = np.bincount(lab, weights=area_k)
    big = piece_area >= min_piece * area_k.sum()
    idx = np.flatnonzero(keep)
    keep[idx[~big[lab]]] = False
    info = {"faces": int(len(f)), "kept": int(keep.sum()), "zero_area_removed": n_zero,
            "piece_faces_removed": int((~big[lab]).sum()), "pieces": int(len(piece_area)),
            "pieces_removed": int((~big).sum()), "area_removed_share": float(a[~keep].sum() / max(a.sum(), 1e-30))}
    return keep, info
