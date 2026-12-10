import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from colour_boundary_check import edges_of_flipped  # noqa: E402
from tsplus_mesh_eval import edge_samples  # noqa: E402

# a strip of three triangles: 0-1-2, 1-3-2, 2-3-4 (edges 1-2 and 2-3 are shared)
V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 2, 0]], float)
F = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]])


def test_edge_samples_returns_each_points_edge():
    pts, w, e, idx = edge_samples(V, F, 0.1, return_edges=True)
    p2, w2 = edge_samples(V, F, 0.1)
    assert np.array_equal(pts, p2) and np.array_equal(w, w2)          # same points as without return_edges
    assert len(e) == 7 and np.all(e[:, 0] < e[:, 1])
    a, b = V[e[idx, 0]], V[e[idx, 1]]                                  # every point lies on its edge
    t = ((pts - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
    assert np.allclose(a + t[:, None] * (b - a), pts) and np.all((t > 0) & (t < 1))
    assert np.allclose(np.bincount(idx, weights=w), np.linalg.norm(V[e[:, 1]] - V[e[:, 0]], axis=1))


def test_edges_of_flipped_marks_exactly_the_edges_of_flipped_faces():
    _, _, e, _ = edge_samples(V, F, 0.1, return_edges=True)
    got = {tuple(x) for x in e[edges_of_flipped(F, e, np.array([False, True, False]))]}
    assert got == {(1, 2), (1, 3), (2, 3)}                             # the middle face's three edges
    assert not edges_of_flipped(F, e, np.zeros(3, bool)).any()
    assert edges_of_flipped(F, e, np.ones(3, bool)).all()
