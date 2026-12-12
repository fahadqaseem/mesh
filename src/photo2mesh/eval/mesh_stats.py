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


# --- Large meshes (millions of faces: Triangle Splatting+, Mesh Splatting scenes) ---------------------------------

def unique_edges_fast(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same result as edges_with_counts (unique undirected edges sorted lexicographically, and the number of faces using
    each), through one int64 key per edge instead of np.unique(axis=0): fast for tens of millions of edges."""
    f = np.asarray(faces, np.int64)
    n = int(f.max()) + 1 if len(f) else 0
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo, hi = e.min(1), e.max(1)
    key, cnt = np.unique(lo * n + hi, return_counts=True)
    return np.stack([key // n, key % n], 1), cnt


def face_edge_neighbours(faces: np.ndarray) -> np.ndarray:
    """Per face, the number of other faces sharing one of its edges: at most 3 on a manifold, more next to non-manifold
    edges. Mesh Splatting's Table 3 ("triangle connectivity", Sec. 4.5) reports this distribution (0, 1, 2, 3, 4+)."""
    f = np.asarray(faces, np.int64)
    if not len(f):
        return np.zeros(0, np.int64)
    n = int(f.max()) + 1
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])      # rows k*F + i: edge k of face i
    _, inv, cnt = np.unique(e.min(1) * n + e.max(1), return_inverse=True, return_counts=True)
    return (cnt[inv.ravel()] - 1).reshape(3, -1).sum(0)


def components_fast(faces: np.ndarray) -> int:
    """Number of connected components, faces joined through shared vertices (as face_components), with scipy."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = np.asarray(faces, np.int64)
    if not len(f):
        return 0
    used, inv = np.unique(f, return_inverse=True)
    g = inv.reshape(f.shape)
    rows = np.concatenate([g[:, 0], g[:, 1]])
    cols = np.concatenate([g[:, 1], g[:, 2]])
    adj = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(used), len(used)))
    return int(connected_components(adj, directed=False)[0])


def percentiles(x: np.ndarray, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict[str, float]:
    """min, mean, the given percentiles and max of the finite values of x, keyed 'min', 'mean', 'p5', ..., 'max'."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    out = {"min": float(x.min()), "mean": float(x.mean())}
    out.update({f"p{q:g}": float(v) for q, v in zip(qs, np.percentile(x, qs))})
    out["max"] = float(x.max())
    return out


def nerfpp_radius(centres: np.ndarray) -> float:
    """3DGS's scene radius (getNerfppNorm): 1.1 x the largest distance of a camera centre from their mean."""
    c = np.asarray(centres, np.float64)
    return float(1.1 * np.linalg.norm(c - c.mean(0), axis=1).max())


def mesh_report(vertices: np.ndarray, faces: np.ndarray, cam_centres: np.ndarray | None = None,
                focal_px: float | None = None) -> dict:
    """Size, connectivity, edge-length and triangle-shape statistics of an indexed triangle mesh.

    Edge lengths are over unique edges, in scene units and relative to the median edge and to the bounding-box
    diagonal of the used vertices. With camera centres: also relative to 3DGS's scene radius, and the length an edge
    covers in pixels at the nearest camera centre (length x focal / distance; the nearest camera need not see the
    edge, so this is the finest view resolution available, not a measured footprint). Aspect ratio = R / (2r) per face
    (1 = equilateral; aspect_ratio)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    used = np.unique(f)
    e, cnt = unique_edges_fast(f)
    vu = v[used]
    diag = float(np.linalg.norm(vu.max(0) - vu.min(0)))
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    med = float(np.median(length))
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ar = aspect_ratio(v, f)
    side = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1), np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1),
                     np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        edge_ratio = side.max(1) / side.min(1)
    val = np.bincount(e.ravel(), minlength=len(v))[used]
    inc = np.bincount(f.ravel(), minlength=len(v))[used]
    nb = face_edge_neighbours(f)
    rep = {
        "V_stored": int(len(v)), "V_used": int(len(used)), "F": int(len(f)),
        "F_over_V": len(f) / max(len(used), 1), "V_over_F": len(used) / max(len(f), 1),
        "faces_repeating_a_vertex": int(((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])).sum()),
        "zero_area_faces": int((area <= 0).sum()),
        "edges": int(len(e)), "boundary_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum()),
        "boundary_edge_share": float((cnt == 1).mean()), "nonmanifold_edge_share": float((cnt > 2).mean()),
        "components": components_fast(f),
        "valence": {"mean": float(val.mean()), "median": float(np.median(val)), "share_le4": float((val <= 4).mean()),
                    "share_6": float((val == 6).mean())},
        # Mesh Splatting's own measures (supplement Sec. 5.4: "vertex valence" = incident triangles; Table 3)
        "triangles_per_vertex": {"mean": float(inc.mean()), "median": float(np.median(inc)),
                                 "share_le4": float((inc <= 4).mean()),
                                 "share_5_8": float(((inc >= 5) & (inc <= 8)).mean())},
        "face_edge_neighbours": {"mean": float(nb.mean()),
                                 "shares": {**{str(k): float((nb == k).mean()) for k in range(4)},
                                            "4+": float((nb >= 4).mean())}},
        "bbox_diag": diag,
        "edge_length": percentiles(length),
        "edge_length_over_median": percentiles(length / med),
        "edge_length_over_bbox_diag": percentiles(length / diag),
        "edge_length_cv": float(length.std() / length.mean()),
        "edge_length_p95_over_p5": float(np.percentile(length, 95) / np.percentile(length, 5)),
        "face_area": percentiles(area),
        "aspect_ratio": percentiles(ar),
        "aspect_ratio_shares": {f">={t:g}": float((ar >= t).mean()) for t in (1.5, 2, 3, 5, 10, 100)},
        "aspect_ratio_hist": histogram(ar),
        "edge_ratio_max_over_min": percentiles(edge_ratio),
    }
    if cam_centres is not None:
        from scipy.spatial import cKDTree

        c = np.asarray(cam_centres, np.float64)
        radius = nerfpp_radius(c)
        rep["scene_radius_nerfpp"] = radius
        rep["edge_length_over_scene_radius"] = percentiles(length / radius)
        dist, _ = cKDTree(c).query(0.5 * (v[e[:, 0]] + v[e[:, 1]]))
        rep["edge_distance_to_nearest_camera_over_radius"] = percentiles(dist / radius)
        px = length * focal_px / np.maximum(dist, 1e-12) if focal_px else None
        if focal_px:
            rep["focal_px"] = float(focal_px)
            rep["edge_px_at_nearest_camera"] = percentiles(px)
        rep["edge_length_by_camera_distance"] = distance_bins(length / radius, dist / radius, px)
    return rep


def distance_bins(length_over_radius: np.ndarray, dist_over_radius: np.ndarray, px: np.ndarray | None = None,
                  n_bins: int = 5) -> list[dict]:
    """Median edge length per quantile bin of the distance to the nearest camera (all over the scene radius): does
    the density follow the distance to the cameras? One dict per bin: distance range, edge count, median length, and
    the median length in pixels at that camera if given."""
    edges_q = np.quantile(dist_over_radius, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges_q, dist_over_radius, side="right") - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        row = {"dist_from": float(edges_q[b]), "dist_to": float(edges_q[b + 1]), "edges": int(m.sum()),
               "median_length": float(np.median(length_over_radius[m])) if m.any() else float("nan")}
        if px is not None:
            row["median_px"] = float(np.median(px[m])) if m.any() else float("nan")
        out.append(row)
    return out
