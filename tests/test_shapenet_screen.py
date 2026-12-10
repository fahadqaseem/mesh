import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from render_views import look_at  # noqa: E402
from shapenet_screen import colour_groups, seen_mask, sphere_poses, srgb_to_lab  # noqa: E402


def test_srgb_to_lab_reference_values():
    lab = srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert np.allclose(lab[0], [100, 0, 0], atol=0.05)
    assert np.allclose(lab[1], [0, 0, 0], atol=1e-6)
    assert np.allclose(lab[2], [53.24, 80.09, 67.20], atol=0.1)    # sRGB red, D65


def test_colour_groups_merges_near_colours_and_drops_small_ones():
    rgb = np.array([[0.8, 0.1, 0.1], [0.75, 0.12, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.5, 0.5, 0.5]])
    area = np.array([0.5, 0.2, 0.25, 0.04, 0.0])                     # zero-area face ignored
    g = colour_groups(rgb, area, min_share=0.05, min_de=25.0)
    assert len(g) == 2                                               # red (two near reds merged), blue; green < 5%
    assert np.isclose(g[0]["share"], 0.70 / 0.99) and np.isclose(g[1]["share"], 0.25 / 0.99)
    assert g[0]["rgb"][0] > 0.7 and g[1]["rgb"][2] > 0.7


def test_seen_mask_depth_test():
    pose = look_at(np.array([0.0, 0.0, 3.0]), np.zeros(3))
    depth = np.zeros((100, 100))
    depth[25:75, 25:75] = 3.0                                        # a square of surface at z = 0
    pts = np.array([[0.0, 0.0, 0.0],                                 # on the surface: seen
                    [0.0, 0.0, -0.5],                                # behind it: hidden
                    [0.1, 0.1, 0.01],                                # just in front: seen
                    [5.0, 0.0, 0.0],                                 # outside the image
                    [0.0, 0.0, 4.0]])                                # behind the camera
    assert seen_mask(pts, depth, pose).tolist() == [True, False, True, False, False]


def test_sphere_poses_look_at_origin():
    poses = sphere_poses(50, radius=3.0)
    assert len(poses) == 50
    for p in poses:
        eye = p[:3, 3]
        assert np.isclose(np.linalg.norm(eye), 3.0)
        assert np.allclose(p[:3, 2], eye / 3.0)                      # the camera looks down -Z, at the origin
        assert np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-9)
    ys = np.array([p[1, 3] for p in poses])
    assert ys.min() < -2.9 and ys.max() > 2.9                        # covers below and above


def test_baked_copy_keeps_flat_material_colour_without_uv():
    import trimesh
    from render_views import baked_copy
    m = trimesh.creation.box()
    m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.SimpleMaterial(diffuse=[200, 30, 30, 255]))
    out = baked_copy(m)
    assert np.all(np.asarray(out.visual.face_colors)[:, :3] == [200, 30, 30])


def test_two_sided_doubles_faces_with_reversed_winding():
    import trimesh
    from render_views import two_sided
    m = trimesh.creation.box()
    m.visual.face_colors = np.tile([10, 20, 30, 255], (len(m.faces), 1))
    d = two_sided(m)
    n = len(m.faces)
    assert len(d.faces) == 2 * n and np.array_equal(d.faces[n:], m.faces[:, ::-1])
    assert np.allclose(d.face_normals[n:], -m.face_normals)
    assert np.all(np.asarray(d.visual.face_colors)[:, :3] == [10, 20, 30])
