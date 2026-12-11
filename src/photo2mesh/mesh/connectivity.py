"""Connectivity repair with the vertices fixed (plan of 11 Dec, second part, item B: Prof. Zhong's "update the
connectivity", 7 Dec).

Route A's e5nf run (free sliding along the surface) puts its vertices in the right place but tangles the start mesh's
faces over them (44% of faces flipped against the start, area x5.9). Here the vertex positions V stay as they are and
only the face list changes, in two ways:

- flip_repair: edge flips on the existing faces. An interior edge (exactly two faces) is flipped when that lowers the
  number of folds around it (an edge is a fold when its two faces lie on the same side of it, seen along the local
  surface normal, so they overlap instead of continuing each other), or, at the same number of folds, raises the
  smallest angle of the two faces (Delaunay-like; removes slivers). Non-manifold edges (three or more faces, common in
  MeshFlow's meshes) and boundary edges are never flipped. The face count and every vertex stay.
- ball_pivot: the same vertices triangulated again from scratch (Open3D's ball pivoting), with normals estimated from
  the vertices themselves. It may leave holes and drops vertices it cannot reach.

The local normal used by the fold test is a sign-free axis per vertex (pca_axes: the smallest principal axis of its k
nearest vertices), so neither method looks at the GT or at the faces' winding. edge_folds() also takes any axis per
edge, so the evaluation can measure folds against the GT's normals instead.
"""
from __future__ import annotations

import math

import numpy as np


def pca_axes(v: np.ndarray, k: int = 16) -> np.ndarray:
    """Sign-free surface normal axis per point: the eigenvector of the smallest eigenvalue of the covariance of its k
    nearest points (itself included)."""
    from scipy.spatial import cKDTree
    v = np.asarray(v, np.float64)
    _, nb = cKDTree(v).query(v, k=min(k, len(v)))
    p = v[nb] - v[nb].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", p, p)
    return np.linalg.eigh(cov)[1][:, :, 0]


def interior_edges(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges with exactly two faces: (E, 2) sorted vertex pairs, and for each the opposite vertex in each face (E, 2)
    and the two face indices (E, 2)."""
    f = np.asarray(f, np.int64)
    pairs = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    e = np.concatenate([np.sort(f[:, [i, j]], axis=1) for i, j, _ in pairs])
    opp = np.concatenate([f[:, k] for _, _, k in pairs])
    fid = np.tile(np.arange(len(f)), 3)
    key = e[:, 0] * (int(f.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, e, opp, fid = key[order], e[order], opp[order], fid[order]
    uniq, start, count = np.unique(key, return_index=True, return_counts=True)
    two = start[count == 2]
    return e[two], np.stack([opp[two], opp[two + 1]], 1), np.stack([fid[two], fid[two + 1]], 1)


def edge_folds(v: np.ndarray, f: np.ndarray, axis_edge: np.ndarray | None = None,
               axis_vertex: np.ndarray | None = None) -> dict:
    """Folds of a triangle mesh, winding-free: an interior edge (b, c) with opposite vertices a and d is a fold when a
    and d lie on the same side of the line bc in the plane normal to the local axis, i.e. the two faces overlap.

    The axis is given per interior edge (axis_edge, rows in interior_edges order), or per vertex (axis_vertex: the sum
    of the edge's two vertex axes, signs aligned). Returns the fold mask over the interior edges, the share of
    interior edges that fold, and the share of faces with at least one / at least two fold edges."""
    v = np.asarray(v, np.float64)
    e, opp, fid = interior_edges(f)
    if axis_edge is None:
        a0, a1 = axis_vertex[e[:, 0]], axis_vertex[e[:, 1]]
        a1 = np.where(((a0 * a1).sum(1) < 0)[:, None], -a1, a1)
        axis_edge = a0 + a1
    t = v[e[:, 1]] - v[e[:, 0]]
    s1 = (np.cross(t, v[opp[:, 0]] - v[e[:, 0]]) * axis_edge).sum(1)
    s2 = (np.cross(t, v[opp[:, 1]] - v[e[:, 0]]) * axis_edge).sum(1)
    fold = s1 * s2 > 0
    per_face = np.zeros(len(f), np.int64)
    np.add.at(per_face, fid[fold].ravel(), 1)
    return {"fold": fold, "edges": e, "fold_edge_share": float(fold.mean()) if len(fold) else 0.0,
            "faces_on_fold_share": float((per_face >= 1).mean()), "faces_two_folds_share": float((per_face >= 2).mean()),
            "interior_edges": int(len(e))}


def _sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def _cross(p, q):
    return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def _dot(p, q):
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def _min_angle(p, q, r) -> float:
    """Smallest interior angle of the triangle pqr (radians; 0 if degenerate)."""
    out = math.pi
    for x, y, z in ((p, q, r), (q, r, p), (r, p, q)):
        u, w = _sub(y, x), _sub(z, x)
        nu, nw = math.sqrt(_dot(u, u)), math.sqrt(_dot(w, w))
        if nu == 0.0 or nw == 0.0:
            return 0.0
        out = min(out, math.acos(max(-1.0, min(1.0, _dot(u, w) / (nu * nw)))))
    return out


def flip_repair(v: np.ndarray, f: np.ndarray, axis: np.ndarray, max_flips: int | None = None,
                quality: bool = True, angle_eps: float = 1e-3, quality_below: float | None = None
                ) -> tuple[np.ndarray, dict]:
    """Edge flips with the vertices fixed (see the module docstring). axis: sign-free normal axis per vertex.

    A flip of the interior edge (b, c), faces (a, b, c) and (d, b, c), makes (a, b, d) and (a, d, c); it is allowed
    when a != d, the edge (a, d) does not exist yet and both new faces have a non-zero area. It is made when it lowers
    the folds on the five edges it touches, or keeps them and raises the smallest angle of the two faces by more than
    angle_eps (radians; quality=False: folds only; quality_below: only pairs whose smallest angle is below this, in
    radians, so a mesh's good regions keep their edges). Every accepted flip lowers (folds, -sorted angles) locally, and the
    number of flips is capped (default 50 x the number of faces), so it ends. Returns the new faces (same count; a
    flipped pair keeps the winding of its first face's edge order) and counts."""
    V = [tuple(map(float, p)) for p in np.asarray(v, np.float64)]
    A = [tuple(map(float, p)) for p in np.asarray(axis, np.float64)]
    F = [list(map(int, t)) for t in np.asarray(f, np.int64)]
    max_flips = 50 * len(F) if max_flips is None else max_flips
    ef: dict[tuple[int, int], list[int]] = {}
    for i, (x, y, z) in enumerate(F):
        for p, q in ((x, y), (y, z), (z, x)):
            ef.setdefault((p, q) if p < q else (q, p), []).append(i)

    def key(p: int, q: int) -> tuple[int, int]:
        return (p, q) if p < q else (q, p)

    def opposite(fi: int, p: int, q: int) -> int:
        for x in F[fi]:
            if x != p and x != q:
                return x
        return -1

    def fold(p: int, q: int, x: int, y: int) -> int:
        ap, aq = A[p], A[q]
        if _dot(ap, aq) < 0:
            aq = (-aq[0], -aq[1], -aq[2])
        m = (ap[0] + aq[0], ap[1] + aq[1], ap[2] + aq[2])
        t = _sub(V[q], V[p])
        return int(_dot(_cross(t, _sub(V[x], V[p])), m) * _dot(_cross(t, _sub(V[y], V[p])), m) > 0)

    def outer_fold(p: int, q: int, x: int, skip: int) -> int:
        """Fold of edge (p, q) between a face with opposite vertex x and its other face (not `skip`), if manifold."""
        fs = ef.get(key(p, q), [])
        if len(fs) != 2:
            return 0
        g = fs[0] if fs[1] == skip else fs[1]
        return fold(p, q, x, opposite(g, p, q))

    def area2(p: int, q: int, r: int) -> float:
        c = _cross(_sub(V[q], V[p]), _sub(V[r], V[p]))
        return _dot(c, c)

    def folds_of(e: tuple[int, int]) -> int:
        fs = ef.get(e, [])
        if len(fs) != 2:
            return 0
        return fold(e[0], e[1], opposite(fs[0], *e), opposite(fs[1], *e))

    n_fold0 = sum(folds_of(e) for e in ef)
    queue = list(ef.keys())
    in_q = set(queue)
    flips = fold_flips = quality_flips = 0
    while queue and flips < max_flips:
        e = queue.pop()
        in_q.discard(e)
        fs = ef.get(e)
        if not fs or len(fs) != 2:
            continue
        b, c = e
        i1, i2 = fs
        a, d = opposite(i1, b, c), opposite(i2, b, c)
        if a < 0 or d < 0 or a == d or key(a, d) in ef:
            continue
        if area2(a, b, d) <= 0.0 or area2(a, d, c) <= 0.0:
            continue
        before = (fold(b, c, a, d) + outer_fold(a, b, c, i1) + outer_fold(a, c, b, i1)
                  + outer_fold(d, b, c, i2) + outer_fold(d, c, b, i2))
        after = (fold(a, d, b, c) + outer_fold(a, b, d, i1) + outer_fold(b, d, a, i2)
                 + outer_fold(a, c, d, i1) + outer_fold(c, d, a, i2))
        if after > before:
            continue
        if after == before:
            if not quality:
                continue
            q0 = min(_min_angle(V[a], V[b], V[c]), _min_angle(V[d], V[b], V[c]))
            if quality_below is not None and q0 >= quality_below:
                continue
            q1 = min(_min_angle(V[a], V[b], V[d]), _min_angle(V[a], V[d], V[c]))
            if q1 <= q0 + angle_eps:
                continue
            quality_flips += 1
        else:
            fold_flips += 1
        # new faces: keep the first face's orientation of the edge (b -> c or c -> b)
        t1 = F[i1]
        k = t1.index(b)
        forward = t1[(k + 1) % 3] == c                 # face 1 runs b -> c
        F[i1] = [a, b, d] if forward else [a, d, b]
        F[i2] = [a, d, c] if forward else [a, c, d]
        for p, q, old, new in ((a, c, i1, i2), (d, b, i2, i1)):   # these two edges change face
            lst = ef[key(p, q)]
            lst[lst.index(old)] = new
        del ef[e]
        ef[key(a, d)] = [i1, i2]
        flips += 1
        for p, q in ((a, b), (b, d), (d, c), (c, a), (a, d)):
            kk = key(p, q)
            if kk not in in_q:
                queue.append(kk)
                in_q.add(kk)
    n_fold1 = sum(folds_of(e) for e in ef)
    return np.asarray(F, np.int64), {"flips": flips, "fold_flips": fold_flips, "quality_flips": quality_flips,
                                     "capped": flips >= max_flips, "folds_before": n_fold0, "folds_after": n_fold1}


def flip_repair_rounds(v: np.ndarray, f: np.ndarray, axis: np.ndarray, rounds: int = 4,
                       quality_below: float | None = None) -> tuple[np.ndarray, dict]:
    """flip_repair in rounds: first only flips that remove folds, until none is left, then the quality flips (which
    never add a fold); again until a round flips nothing. Quality flips made first can block a fold flip (single moved
    vertex past an edge of its star: 3 folds left with quality on from the start, 0 with folds first)."""
    log = []
    folds0 = None
    for _ in range(rounds):
        f, a = flip_repair(v, f, axis, quality=False)
        f, b = flip_repair(v, f, axis, quality=True, quality_below=quality_below)
        folds0 = a["folds_before"] if folds0 is None else folds0
        log.append({"fold_flips": a["flips"], "quality_flips": b["quality_flips"], "fold_flips_in_quality": b["fold_flips"],
                    "folds_after": b["folds_after"], "capped": a["capped"] or b["capped"]})
        if a["flips"] + b["flips"] == 0:
            break
    return f, {"folds_before": folds0, "folds_after": log[-1]["folds_after"], "rounds": log,
               "flips": sum(r["fold_flips"] + r["quality_flips"] + r["fold_flips_in_quality"] for r in log)}


def ball_pivot(v: np.ndarray, edge: float, k: int = 16, radii: tuple[float, ...] = (0.5, 0.7, 1.0, 1.4, 2.0, 2.8)
               ) -> tuple[np.ndarray, dict]:
    """The same vertices triangulated again by Open3D's ball pivoting: normals from the vertices themselves (k-NN
    PCA, oriented consistently over a tangent-plane graph, then outward on the whole), ball radii = radii x edge.
    Returns faces indexing v (unreached vertices stay in v, unused) and counts."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(v, np.float64)))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(k))
    pc.orient_normals_consistent_tangent_plane(k)
    n = np.asarray(pc.normals)
    c = np.asarray(v, np.float64).mean(0)
    if ((np.asarray(v) - c) * n).sum(1).mean() < 0:              # outward on the whole (no effect on the faces' set)
        pc.normals = o3d.utility.Vector3dVector(-n)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pc, o3d.utility.DoubleVector([r * edge for r in radii]))
    out = np.asarray(mesh.triangles, np.int64)
    vm = np.asarray(mesh.vertices)
    if len(vm) != len(v) or not np.allclose(vm, v):
        raise RuntimeError("ball pivoting changed the vertex array")
    return out, {"radii": [r * edge for r in radii], "faces": int(len(out)),
                 "vertices_used": int(np.unique(out).size), "vertices": int(len(v))}
