"""Smoke test of effrdel, Mesh Splatting's restricted Delaunay step (rdel.run), on a GPU node before a long run.

rdel.run tetrahedralises all the vertices it is given (SciPy / Qhull), keeps only the Delaunay faces shared by two
tetrahedra (rdel/__init__.py:55, `face_tet[:, 1] >= 0`: faces on the convex hull are dropped), and returns those whose
dual Voronoi edge, the segment between the two circumcentres, hits the input faces. So a lone convex surface gives
nothing back: every face of an icosphere is a hull face (job 43682836: 0 faces). Here the vertices are an icosphere
(the input faces) plus one point at its centre and a coarse shell of points at twice its radius (in the
tetrahedralisation, not in the input faces). Each icosphere face then lies between a tetrahedron with the centre
(circumcentre at about half the radius) and one with a shell point (circumcentre outside the sphere), so its dual
segment crosses the sphere through the face itself, while no other dual segment reaches the sphere: the result should
be the icosphere's own faces. Called as Mesh Splatting calls it (scene/triangle_model.py:840-845: float32 vertices,
int32 faces, orient=False). Prints the Taichi version and backend: on the Grid, taichi 1.7.1 stands in for gstaichi
(slurm/meshsplat_setup.sbatch). Exits non-zero if the face count is off by more than 10% or under 90% of the output
faces are input faces.
    python scripts/rdel_smoke.py [--subdivisions 4]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import trimesh


def test_points(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (centre, icosphere, shell at radius 2) and the icosphere's faces, indexed into those vertices."""
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    shell = trimesh.creation.icosphere(subdivisions=max(1, subdivisions - 2)).vertices * 2.0
    v = np.concatenate([np.zeros((1, 3)), sphere.vertices, shell]).astype(np.float32)
    return v, (np.asarray(sphere.faces) + 1).astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdivisions", type=int, default=4)
    args = ap.parse_args()
    import gstaichi as ti
    import rdel

    v, f = test_points(args.subdivisions)
    t = time.time()
    out = np.asarray(rdel.run(v, f, verbose=False, orient=False))
    dt = time.time() - t
    arch = ti.lang.impl.current_cfg().arch
    a = {tuple(sorted(x)) for x in f.tolist()}
    b = {tuple(sorted(x)) for x in out.tolist()}
    share = len(a & b) / max(1, len(b))
    print(f"[rdel] {ti.__name__} {ti.__version__} backend {arch}; icosphere F {len(a)} (V {len(v)} with the centre and "
          f"the shell) -> restricted Delaunay F {len(b)} ({len(out)} rows), {100 * share:.2f}% of them input faces, "
          f"{len(a - b)} input faces missing, {dt:.1f} s")
    if not (0.9 * len(a) <= len(b) <= 1.1 * len(a) and share > 0.9):
        raise SystemExit("[rdel] unexpected result")


if __name__ == "__main__":
    main()
