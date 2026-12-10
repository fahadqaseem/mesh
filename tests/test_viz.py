import numpy as np

from photo2mesh.viz import project, rasterize, render_mesh


def _camera(dist=3.0):
    c2w = np.eye(4)
    c2w[2, 3] = dist                       # at +Z looking down -Z at the origin (OpenGL convention)
    return c2w


def test_project_centre_and_axes():
    uv, z = project(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]), _camera(), 100)
    assert np.allclose(uv[0], [50, 50]) and np.isclose(z[0], 3.0)
    assert uv[1, 0] > 50 and uv[2, 1] < 50                         # +x to the right, +y up (rows grow downwards)


def test_rasterize_square_depth_and_coverage():
    v = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    zbuf, fid, bary = rasterize(v, f, _camera(), 64)
    hit = fid >= 0
    f_px = 32 / np.tan(np.deg2rad(20))
    half = f_px / 3.0                                              # half side of the square in pixels
    assert abs(hit.sum() - (2 * half) ** 2) / (2 * half) ** 2 < 0.06
    assert np.allclose(zbuf[hit], 3.0) and np.allclose(bary[hit].sum(-1), 1.0)


def test_nearer_face_wins_and_wire_draws():
    tri = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float)
    v = np.concatenate([tri, tri + [0, 0, 1.0]])                   # second copy 1 unit nearer the camera
    zbuf, fid, _ = rasterize(v, np.array([[0, 1, 2], [3, 4, 5]]), _camera(), 64)
    assert (fid[fid >= 0] == 1).all() and np.allclose(zbuf[fid >= 0], 2.0)
    img = render_mesh(tri, np.array([[0, 1, 2]]), _camera(), 64, wire=True)
    assert img.shape == (64, 64, 3) and (img.sum(-1) < 1.0).any()
