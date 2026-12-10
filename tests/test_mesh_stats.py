import numpy as np
import trimesh

from photo2mesh.eval.mesh_stats import (aspect_ratio, clean_indexed_mesh, connectivity, flipped_faces, histogram,
                                        valence)


def test_aspect_ratio_reference_triangles():
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 1, 0], [2, 0, 0], [4, 0, 0]], float)
    ar = aspect_ratio(v, np.array([[0, 1, 2], [0, 1, 3], [0, 4, 5]]))
    assert np.isclose(ar[0], 1.0)                                  # equilateral
    assert np.isclose(ar[1], 1 / (2 * (np.sqrt(2) - 1)))           # right isosceles: R/(2r) = 1.2071
    assert np.isinf(ar[2])                                         # collinear


def test_icosahedron_connectivity_and_valence():
    m = trimesh.creation.icosahedron()
    c = connectivity(m.vertices, m.faces)
    assert c["closed"] and c["components"] == 1 and c["boundary_edges"] == 0 and c["nonmanifold_edges"] == 0
    assert np.isclose(c["tri_per_vertex"], 5.0) and c["edges"] == 30
    assert (valence(m.faces, len(m.vertices)) == 5).all()


def test_open_and_split_mesh():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [6, 5, 5], [5, 6, 5]], float)
    c = connectivity(v, np.array([[0, 1, 2], [3, 4, 5]]))
    assert c["components"] == 2 and c["boundary_edges"] == 6 and not c["closed"]


def test_clean_merges_duplicates_and_keeps_winding():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [9, 9, 9]], float)
    f = np.array([[0, 1, 2], [3, 4, 2], [0, 0, 1], [2, 1, 0]])     # vertex 3 = vertex 1; a degenerate; a duplicate
    v2, f2, info = clean_indexed_mesh(v, f)
    assert len(v2) == 4 and info["merged_vertices"] == 1 and info["unused_vertices"] == 1
    assert info["faces_repeating_a_vertex"] == 1 and info["duplicate_faces"] == 1
    assert f2.tolist() == [[0, 1, 2], [1, 3, 2]]


def test_flipped_faces_and_histogram():
    v0 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    f = np.array([[0, 1, 2], [1, 3, 2]])
    v1 = v0.copy()
    v1[3] = [-0.2, -0.2, 0]                                        # pulls the second face over: its normal reverses
    assert flipped_faces(v0, v1, f).tolist() == [False, True]
    h = histogram(np.array([1.0, 1.2, 4.0, np.inf]))
    assert h["1-1.5"] == 0.5 and h["3-5"] == 0.25 and h[">=10"] == 0.25
