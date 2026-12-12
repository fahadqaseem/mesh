#!/bin/bash
#SBATCH --job-name=ms-setup
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Build the Mesh Splatting env (third_party/mesh-splatting, Held et al., CVPR 2026) on a CPU node -> .envs/meshsplat.
#   sbatch slurm/meshsplat_setup.sbatch          (REBUILD=1 rebuilds the compiled modules from scratch)
# README install: Python 3.11, CUDA 12.6, torch 2.7.1 / torchvision 0.22.1, requirements.txt, compile.sh
# (submodules/diff-triangle-mesh-rasterization), submodules/simple-knn, submodules/effrdel (pip install -e).
# Changes for the Grid (glibc 2.17), the same choices as slurm/ts_setup.sbatch made for TS+:
#  - torch 2.6.0+cu124 / torchvision 0.21.0 (2.7.x wheels need glibc 2.28); nvcc from the Grid's CUDA 12.4 (it must
#    match torch's CUDA), gcc 9.3.1 (devtoolset-9) as the host compiler.
#  - effrdel needs gstaichi (Genesis's fork of Taichi) and libigl; their current wheels need glibc >= 2.27. libigl:
#    2.5.1, the newest manylinux2014 wheel (effrdel uses igl only for bfs_orient, which Mesh Splatting does not call:
#    orient=False in scene/triangle_model.py). gstaichi: every wheel needs glibc 2.27, also 2.0.0-2.4.0, which are
#    tagged manylinux2014 (first build, job 43681250: "/lib64/libm.so.6: version GLIBC_2.27 not found"). The original
#    taichi 1.7.1 (the newest real manylinux2014 cp311 wheel) stands in: effrdel's intersect.py uses only core Taichi
#    (init, field, Vector.field, kernel, func, types.ndarray/vector, static, cast, min/max/abs, Vector.zero), the same
#    in both. Its `import gstaichi as ti` gets taichi through a 3-line shim, .envs/meshsplat-build/shim/gstaichi,
#    put on the path by a .pth file; effrdel's code is unchanged.
#  - effrdel compiles its BVH with -march=native; the build copy drops that flag (the CPU of the build node is not
#    the CPU of the GPU node).
#  - mmcv 1.7.2 without compiled ops (for Metric3D in extract_normals.py), as in the TS+ env.
#  - fused-ssim (README: optional speed-up) is not installed; our TS+ env has no fused SSIM either.
#  - Sources are copied to .envs/meshsplat-build/ and built there: third_party/ is never written to.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO=third_party/mesh-splatting
ENV=$PWD/.envs/meshsplat; BUILD=$PWD/.envs/meshsplat-build
export PATH=/wsu/el7/gnu9/9.1.0/root/usr/bin:/wsu/el7/cuda/12.4/bin:$PATH
export CUDA_HOME=/wsu/el7/cuda/12.4 CC=gcc CXX=g++
export TORCH_CUDA_ARCH_LIST="8.9;9.0"          # L40S (sm_89), H200 (sm_90)
export MAX_JOBS=$SLURM_CPUS_PER_TASK FORCE_CUDA=1
export CONDA_PKGS_DIRS=$PWD/.envs/pkgs PIP_CACHE_DIR=$PWD/.envs/pip-cache
echo "[setup] meshsplat on $(hostname) $(date -Is); repo $(git -C $REPO rev-parse --short HEAD)"
git -C $REPO submodule status --recursive
gcc --version | head -1; nvcc --version | tail -1

module load python/3.7
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -x $ENV/bin/python ] || conda create -y -q -p $ENV -c conda-forge --override-channels python=3.11 pip
export PATH=$ENV/bin:$PATH
PIP="python -m pip"
$PIP install -q --only-binary :all: torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# requirements.txt (lpips plyfile mediapy opencv-python matplotlib tqdm trimesh mmengine mmcv timm) with the TS+ env's
# pins, joblib (utils/make_depth_scale.py), effrdel's dependencies (pyproject: trimesh scipy gstaichi libigl) and its
# build tools
$PIP uninstall -y -q gstaichi 2>/dev/null || true        # from the first build (needs glibc 2.27)
$PIP install -q --only-binary :all: "numpy<2" tqdm plyfile lpips mediapy "opencv-python<4.11" trimesh matplotlib \
    mmengine timm scipy joblib "taichi==1.7.1" "libigl==2.5.1" "pybind11>=2.11" "setuptools>=68,<70" wheel
MMCV_WITH_OPS=0 $PIP install -q --build-constraint envs/build_constraints_old_setuptools.txt mmcv==1.7.2
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# compiled modules already built are kept (REBUILD=1 forces a clean rebuild)
[ "${REBUILD:-0}" = 1 ] && rm -rf $BUILD
mkdir -p $BUILD
[ -d $BUILD/submodules ] || cp -r $REPO/submodules $BUILD/
python -c "import diff_triangle_rasterization._C" 2>/dev/null || \
    $PIP install -q --no-build-isolation $BUILD/submodules/diff-triangle-mesh-rasterization
python -c "import simple_knn._C" 2>/dev/null || $PIP install -q --no-build-isolation $BUILD/submodules/simple-knn
sed -i 's/"-O3", "-march=native", /"-O3", /' $BUILD/submodules/effrdel/setup.py
grep -n '"-O3"' $BUILD/submodules/effrdel/setup.py
python -c "import rdel" 2>/dev/null || $PIP install -q --no-build-isolation --no-deps -e $BUILD/submodules/effrdel
# gstaichi -> taichi shim (see the header)
mkdir -p $BUILD/shim/gstaichi
printf '%s\n' '"""Stand-in for gstaichi on the Grid (glibc 2.17): the original taichi 1.7.1 (slurm/meshsplat_setup.sbatch)."""' \
    'import sys, taichi' 'sys.modules[__name__] = taichi' > $BUILD/shim/gstaichi/__init__.py
cat $BUILD/shim/gstaichi/__init__.py
echo "$BUILD/shim" > "$(python -c 'import site; print(site.getsitepackages()[0])')/gstaichi_shim.pth"

# import test (no GPU here: the CUDA paths run in the GPU job, scripts/rdel_smoke.py). Written to a file: Taichi
# compiles a kernel from its source file, which a script on stdin does not have.
cat > $BUILD/import_check.py <<'EOF'
import torch, numpy, scipy, trimesh, igl, lpips, mmcv, mmengine, timm
import gstaichi as ti
assert ti.__name__ == "taichi", ti.__name__
import diff_triangle_rasterization, simple_knn._C, rdel, intersect, tetutils
from diff_triangle_rasterization import SparseGaussianAdam
ti.init(arch=ti.cpu, default_fp=ti.f32)           # a kernel with torch ndarrays, as effrdel's intersect.py runs them
@ti.kernel
def half(a: ti.types.ndarray(dtype=ti.f32, ndim=1), out: ti.types.ndarray(dtype=ti.i8, ndim=1)):
    for i in range(a.shape[0]):
        out[i] = ti.i8(1) if a[i] * 2.0 > 1.0 else ti.i8(0)
a = torch.linspace(0, 1, 11); out = torch.zeros(11, dtype=torch.int8); half(a, out)
assert out.tolist() == [0] * 6 + [1] * 5, out.tolist()
print("imports ok: numpy", numpy.__version__, "scipy", scipy.__version__, "gstaichi ->", ti.__name__, ti.__version__,
      "igl", getattr(igl, "__version__", "?"), "mmcv", mmcv.__version__, "rdel from", rdel.__file__,
      "intersect from", intersect.__file__)
EOF
python $BUILD/import_check.py
$PIP check || true
$PIP freeze > $BUILD/pip_freeze.txt
echo "[setup] done $(date -Is)"
