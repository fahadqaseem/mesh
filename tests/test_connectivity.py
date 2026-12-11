"""Connectivity repair with fixed vertices (photo2mesh.mesh.connectivity)."""
import numpy as np

from photo2mesh.mesh.connectivity import (ball_pivot, edge_folds, flip_repair, flip_repair_rounds, interior_edges,
                                          pca_axes)

Z = np.array([0.0, 0.0, 1.0])


def grid(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], 1)
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            p = i * n + j
            f += [[p, p + 1, p + n + 1], [p, p + n + 1, p + n]]
    return v, np.asarray(f)


def test_flat_grid_has_no_folds():
    v, f = grid()
    out = edge_folds(v, f, axis_vertex=np.tile(Z, (len(v), 1)))
    assert out["fold_edge_share"] == 0.0 and out["interior_edges"] > 0


def test_fold_is_flipped_away():
    # d lies inside triangle (a, b, c): faces (a, b, c) and (d, b, c) overlap across b-c
    v = np.array([[1.0, 1.0, 0], [0.0, 0.0, 0], [2.0, 0.0, 0], [1.0, 0.5, 0]])      # a, b, c, d
    f = np.array([[0, 1, 2], [3, 2, 1]])
    ax = np.tile(Z, (4, 1))
    assert edge_folds(v, f, axis_vertex=ax)["fold"].sum() == 1
    f2, info = flip_repair(v, f, ax)
    assert info["fold_flips"] == 1 and info["folds_after"] == 0
    assert edge_folds(v, f2, axis_vertex=ax)["fold"].sum() == 0
    assert sorted(map(tuple, np.sort(f2, 1))) == [(0, 1, 3), (0, 2, 3)]


def test_sliver_pair_is_flipped_to_the_short_diagonal():
    v = np.array([[0.0, 1.0, 0], [-3.0, 0.0, 0], [3.0, 0.0, 0], [0.0, -1.0, 0]])     # a, b, c, d
    f = np.array([[0, 1, 2], [3, 2, 1]])
    f2, info = flip_repair(v, f, np.tile(Z, (4, 1)))
    assert info["quality_flips"] == 1
    e, _, _ = interior_edges(f2)
    assert e.tolist() == [[0, 3]]
    # winding stays consistent: both new faces point the same way
    n = np.cross(v[f2[:, 1]] - v[f2[:, 0]], v[f2[:, 2]] - v[f2[:, 0]])
    assert n[0] @ n[1] > 0


def test_tangled_grid_untangles():
    v, f = grid(7)
    rng = np.random.default_rng(0)
    w = v.copy()
    inner = [i for i in range(len(v)) if 0 < v[i, 0] < 6 and 0 < v[i, 1] < 6]
    w[inner, :2] += rng.uniform(-0.2, 0.2, (len(inner), 2))                       # small jitter
    w[24, :2] += [1.6, 0.25]                                                      # one vertex past its neighbour
    ax = np.tile(Z, (len(v), 1))
    before = edge_folds(w, f, axis_vertex=ax)["fold"].sum()
    f2, info = flip_repair(w, f, ax)
    # greedy flips never add folds; a vertex moved past its neighbour (1.6 cells) is only partly untangled (4 -> 3
    # folds here): no single flip lowers the count, which is why the repair also has a re-triangulation
    assert before == info["folds_before"] > info["folds_after"] > 0
    assert len(f2) == len(f) and edge_folds(w, f2, axis_vertex=ax)["fold"].sum() == info["folds_after"]


def test_small_moves_are_untangled():
    v, f = grid(7)
    w = v.copy()
    w[24, :2] += [1.2, 0.5]                                                       # past an edge of its star
    ax = np.tile(Z, (len(v), 1))
    assert edge_folds(w, f, axis_vertex=ax)["fold"].sum() == 3
    assert flip_repair(w, f, ax)[1]["folds_after"] == 3                           # quality flips first: stuck
    f2, info = flip_repair_rounds(w, f, ax)                                       # folds first: untangled
    assert info["folds_after"] == 0 and edge_folds(w, f2, axis_vertex=ax)["fold"].sum() == 0


def test_pca_axes_of_a_plane():
    rng = np.random.default_rng(1)
    p = np.c_[rng.uniform(size=(200, 2)), np.zeros(200)]
    assert np.allclose(np.abs(pca_axes(p)[:, 2]), 1.0)


def test_ball_pivot_keeps_the_vertices():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(800, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    f, info = ball_pivot(p, edge=0.15)
    assert len(f) > 1000 and f.max() < len(p) and info["vertices"] == len(p)
