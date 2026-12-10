#!/bin/bash
#SBATCH --job-name=p2m-render-env
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Render env at ~/mesh/.envs/render for scripts/render_views.py on CPU nodes: pyrender with OSMesa (Mesa llvmpipe), no GPU.
# Own env because pyrender pins an old PyOpenGL that must not touch the pipeline env (.envs/p2m). trimesh and numpy
# match .envs/p2m so subdivision and the procedural texture are computed the same way.
# Use: PYOPENGL_PLATFORM=osmesa .envs/render/bin/python scripts/render_views.py ...
set -eo pipefail
cd ~/mesh
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV=$PWD/.envs/render
export CONDA_PKGS_DIRS=$PWD/.envs/pkgs PIP_CACHE_DIR=$PWD/.envs/pip-cache
# conda only for Python and Mesa: mesalib 24.3.4 is the last conda-forge series with libOSMesa (Mesa 25.1 removed
# OSMesa; 25.x builds ship no GL libraries at all). Everything else from pip wheels (a joint conda solve took > 15 min).
rm -rf $ENV
conda create -y -q -p $ENV -c conda-forge --override-channels python=3.11 pip "mesalib=24.3.4"
ls $ENV/lib/libOSMesa* || { echo "no libOSMesa in mesalib 24.3.4"; exit 1; }
$ENV/bin/pip install -q --only-binary :all: "numpy==2.2.6" scipy pillow networkx "trimesh==4.10.1" pyrender
$ENV/bin/pip install -q --only-binary :all: "PyOpenGL==3.1.7"   # pyrender pins 3.1.0, whose OSMesa bindings are broken
PYOPENGL_PLATFORM=osmesa $ENV/bin/python - <<'PY'
import numpy as np, trimesh, pyrender
s = pyrender.Scene(bg_color=[1, 1, 1, 1]); s.add(pyrender.Mesh.from_trimesh(trimesh.creation.box(), smooth=False))
c = np.eye(4); c[2, 3] = 3
s.add(pyrender.PerspectiveCamera(yfov=0.7), pose=c); s.add(pyrender.DirectionalLight(intensity=3.0), pose=c)
r = pyrender.OffscreenRenderer(64, 64); col, d = r.render(s); r.delete()
print("[render env] OSMesa ok:", col.shape, "object pixels", int((d > 0).sum()), "trimesh", trimesh.__version__, "numpy", np.__version__)
PY
