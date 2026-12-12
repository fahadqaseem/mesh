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


def test_fast_edges_and_components_match_reference():
    from photo2mesh.eval.mesh_stats import components_fast, edges_with_counts, face_components, unique_edges_fast

    rng = np.random.default_rng(0)
    m = trimesh.creation.icosphere(subdivisions=2)
    f = np.concatenate([m.faces, rng.integers(0, len(m.vertices), (40, 3)), m.faces[:7]])  # extra and repeated faces
    e1, c1 = edges_with_counts(f)
    e2, c2 = unique_edges_fast(f)
    assert (e1 == e2).all() and (c1 == c2).all()
    two = np.concatenate([m.faces, m.faces + len(m.vertices)])
    assert components_fast(two) == face_components(two) == 2


def test_mesh_report_on_a_regular_icosahedron():
    from photo2mesh.eval.mesh_stats import mesh_report, nerfpp_radius

    m = trimesh.creation.icosahedron()                    # 12 vertices, 20 equilateral faces, 30 equal edges
    cams = np.array([[3.0, 0, 0], [-3.0, 0, 0]])
    r = mesh_report(m.vertices, m.faces, cam_centres=cams, focal_px=100.0)
    assert r["V_used"] == 12 and r["F"] == 20 and r["edges"] == 30 and r["components"] == 1
    assert r["boundary_edges"] == 0 and r["nonmanifold_edges"] == 0 and np.isclose(r["V_over_F"], 0.6)
    assert np.isclose(r["aspect_ratio"]["max"], 1.0) and r["aspect_ratio_shares"][">=1.5"] == 0.0
    assert np.isclose(r["edge_length_over_median"]["p99"], 1.0) and np.isclose(r["edge_length_cv"], 0.0, atol=1e-9)
    assert np.isclose(r["valence"]["mean"], 5.0) and r["valence"]["share_le4"] == 0.0
    assert np.isclose(nerfpp_radius(cams), 3.3) and np.isclose(r["scene_radius_nerfpp"], 3.3)
    # an edge of length L at distance d from the nearest camera covers L * f / d pixels
    L = r["edge_length"]["p50"]
    assert r["edge_px_at_nearest_camera"]["max"] <= 100.0 * L / (3.0 - 1.0) + 1e-9


def test_distance_bins_follow_the_distance():
    from photo2mesh.eval.mesh_stats import distance_bins

    d = np.linspace(0.1, 10.0, 1000)                      # edges twice as long at twice the distance
    rows = distance_bins(0.01 * d, d, px=np.full(1000, 7.0), n_bins=4)
    assert [r["edges"] for r in rows] == [250] * 4
    med = [r["median_length"] for r in rows]
    assert all(a < b for a, b in zip(med, med[1:]))
    assert np.allclose([r["median_length"] / (0.01 * 0.5 * (r["dist_from"] + r["dist_to"])) for r in rows], 1.0,
                       atol=0.02)
    assert all(r["median_px"] == 7.0 for r in rows) and np.isclose(rows[0]["dist_from"], 0.1)


def test_face_edge_neighbours_and_triangles_per_vertex():
    from photo2mesh.eval.mesh_stats import face_edge_neighbours, mesh_report

    tet = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]])       # closed: 3 neighbours each, 3 faces per vertex
    assert face_edge_neighbours(tet).tolist() == [3, 3, 3, 3]
    book = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])                 # three pages on one non-manifold edge
    assert face_edge_neighbours(book).tolist() == [2, 2, 2]
    assert face_edge_neighbours(np.array([[0, 1, 2]])).tolist() == [0]
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    rep = mesh_report(v, tet)
    assert rep["triangles_per_vertex"]["mean"] == 3.0 and rep["face_edge_neighbours"]["shares"]["3"] == 1.0
