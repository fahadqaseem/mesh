"""Regression test: processes that load open3d together with torch or trimesh must exit cleanly.

On the Grid (glibc 2.17) open3d loaded after torch or trimesh segfaulted at exit; the env's sitecustomize
(envs/p2m_sitecustomize.py) and photo2mesh/__init__.py load open3d first.
"""
import subprocess
import sys

import pytest

DIST = ("s=o3d.t.geometry.RaycastingScene(); g=trimesh.creation.icosphere(4); "
        "s.add_triangles(o3d.core.Tensor(np.asarray(g.vertices,'f4')), o3d.core.Tensor(np.asarray(g.faces,'u4'))); "
        "s.compute_distance(o3d.core.Tensor(np.random.rand(20000,3).astype('f4')))")


@pytest.mark.parametrize("code", [
    "import photo2mesh, torch, open3d",
    "import torch, open3d",
    "import trimesh; import numpy as np, open3d as o3d; " + DIST,
    "import numpy as np, trimesh, scipy.spatial, open3d as o3d; " + DIST,
])
def test_clean_exit(code):
    pytest.importorskip("torch")
    pytest.importorskip("open3d")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-500:]
