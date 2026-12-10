"""Connectivity and triangle-shape statistics of an indexed triangle mesh (numpy only).

Used to compare a mesh before and after an optimisation that keeps its connectivity (Triangle Splatting+ started from
a MeshFlow mesh, scripts/tsplus_mesh_eval.py): with fixed topology the connectivity numbers must not change, while
vertex positions, triangle shapes and face orientations can.
"""
from __future__ import annotations

import numpy as np


def clean_indexed_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Merge vertices at identical positions, drop faces that repeat a vertex or repeat another face, drop unused
    vertices. Face winding and face order are kept (first copy of a duplicate face wins)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    uniq, first, inv = np.unique(v, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)                                  # keep the original vertex order
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    v2, f2 = v[first[order]], rank[inv.reshape(-1)][f]
    rep = (f2[:, 0] == f2[:, 1]) | (f2[:, 1] == f2[:, 2]) | (f2[:, 0] == f2[:, 2])
    f2 = f2[~rep]
    _, keep = np.unique(np.sort(f2, axis=1), axis=0, return_index=True)
    dup = len(f2) - len(keep)
    f2 = f2[np.sort(keep)]
    used = np.unique(f2)
    remap = np.full(len(v2), -1, np.int64)
    remap[used] = np.arange(len(used))
    info = {"V_in": int(len(v)), "F_in": int(len(f)), "merged_vertices": int(len(v) - len(uniq)),
            "faces_repeating_a_vertex": int(rep.sum()), "duplicate_faces": int(dup),
            "unused_vertices": int(len(v2) - len(used))}
    return v2[used], remap[f2], info


def edges_with_counts(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (E, 2) and how many faces use each."""
    f = np.asarray(faces, np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def face_components(faces: np.ndarray) -> int:
    """Number of connected components, faces joined through shared vertices (union-find)."""
    f = np.asarray(faces, np.int64)
    parent = np.arange(int(f.max()) + 1 if len(f) else 0)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    return len({find(int(x)) for x in np.unique(f)})


def connectivity(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """V, used V, T, triangles per used vertex (3T / V_used, ~6 for a closed mesh), edge counts, components."""
    f = np.asarray(faces, np.int64)
    used = np.unique(f).size
    _, cnt = edges_with_counts(f)
    return {"V": int(len(vertices)), "V_used": int(used), "T": int(len(f)), "tri_per_vertex": 3 * len(f) / max(used, 1),
            "edges": int(len(cnt)), "boundary_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum()),
            "closed": bool((cnt == 2).all()), "components": face_components(f)}


def valence(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """Number of distinct neighbours of each vertex (0 for unused vertices)."""
    e, _ = edges_with_counts(faces)
    return np.bincount(e.ravel(), minlength=n_vertices)


def face_normals_raw(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unnormalised face normals (cross product, follows the winding); length = 2 x area."""
    t = np.asarray(vertices, np.float64)[np.asarray(faces, np.int64)]
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


def aspect_ratio(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Radius ratio R / (2 r) per face: 1 for an equilateral triangle, growing without bound for slivers (inf if the
    area is 0). Equals abc (a + b + c) / (16 A^2)."""
    t = np.asarray(vertices, np.float64)[np.asarray(faces, np.int64)]
    a = np.linalg.norm(t[:, 1] - t[:, 2], axis=1)
    b = np.linalg.norm(t[:, 2] - t[:, 0], axis=1)
    c = np.linalg.norm(t[:, 0] - t[:, 1], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ar = a * b * c * (a + b + c) / (16.0 * area ** 2)
    return np.where(area > 0, ar, np.inf)


def flipped_faces(v_before: np.ndarray, v_after: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Faces whose normal points against its normal in the start mesh (same faces, moved vertices)."""
    return (face_normals_raw(v_before, faces) * face_normals_raw(v_after, faces)).sum(1) < 0


AR_BINS = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf)


def histogram(x: np.ndarray, bins=AR_BINS) -> dict[str, float]:
    """Share of values in each [lo, hi) bin, as a dict keyed 'lo-hi' (last bin open)."""
    x = np.asarray(x, np.float64)
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        key = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}"
        out[key] = float(((x >= lo) & (x < hi)).mean()) if np.isfinite(hi) else float((x >= lo).mean())
    return out
