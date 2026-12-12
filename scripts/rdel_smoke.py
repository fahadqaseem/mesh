"""Smoke test of effrdel, Mesh Splatting's restricted Delaunay step (rdel.run), on a GPU node before a long run.

The vertices of an icosphere, restricted to the icosphere's own faces, should give back (almost) the same faces. Called
as Mesh Splatting calls it (scene/triangle_model.py:840-845: float32 vertices, int32 faces, orient=False). Prints the
Taichi version and backend: on the Grid, taichi 1.7.1 stands in for gstaichi (slurm/meshsplat_setup.sbatch).
Exits non-zero if the face count is off by more than 10% or under 90% of the output faces are input faces.
    python scripts/rdel_smoke.py [--subdivisions 4]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import trimesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdivisions", type=int, default=4)
    args = ap.parse_args()
    import gstaichi as ti
    import rdel

    m = trimesh.creation.icosphere(subdivisions=args.subdivisions)
    v = np.asarray(m.vertices, np.float32)
    f = np.asarray(m.faces, np.int32)
    t = time.time()
    out = np.asarray(rdel.run(v, f, verbose=False, orient=False))
    dt = time.time() - t
    arch = ti.lang.impl.current_cfg().arch
    a = {tuple(sorted(x)) for x in f.tolist()}
    b = {tuple(sorted(x)) for x in out.tolist()}
    share = len(a & b) / max(1, len(b))
    print(f"[rdel] {ti.__name__} {ti.__version__} backend {arch}; icosphere V {len(v)} F {len(a)} -> restricted "
          f"Delaunay F {len(b)} ({len(out)} rows), {100 * share:.2f}% of them input faces, {dt:.1f} s")
    if not (0.9 * len(a) <= len(b) <= 1.1 * len(a) and share > 0.9):
        raise SystemExit("[rdel] unexpected result")


if __name__ == "__main__":
    main()
