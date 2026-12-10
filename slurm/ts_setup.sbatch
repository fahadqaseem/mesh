#!/bin/bash
#SBATCH --job-name=ts-setup
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Build a Triangle Splatting env on a CPU node (no GPU needed to compile; the import test runs in the GPU job).
#   VARIANT=tsplus sbatch slurm/ts_setup.sbatch   # Triangle Splatting+ (third_party/triangle-splatting2) -> .envs/tsplus
#   VARIANT=ts     sbatch slurm/ts_setup.sbatch   # Triangle Splatting  (third_party/triangle-splatting)  -> .envs/ts
# Grid constraints (CentOS 7, glibc 2.17, gcc 7.3 by default; docs/results/2026-12-06_grid_setup.md):
#  - torch: TS+ asks 2.7.1, TS asks 2.4.0. 2.7.x wheels need glibc 2.28, so TS+ uses 2.6.0+cu124 (newest that
#    installs); TS keeps its 2.4.0, as +cu124.
#  - nvcc must match torch's CUDA exactly for TS+'s Delaunay module (torch_bindings/CMakeLists.txt version check):
#    the Grid's CUDA 12.4 install. gcc 9.3.1 (devtoolset-9, module gnu9) for C++17. Lmod does not change PATH in
#    batch shells here, so both are put on PATH directly (paths from `module show gnu9/9.1.0` / `cuda/12.4`).
#  - Sources are copied to .envs/<variant>-build/ and built there: third_party/ is never written to.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VARIANT=${VARIANT:?set VARIANT=tsplus or VARIANT=ts}
case $VARIANT in
  tsplus) REPO=third_party/triangle-splatting2; RAST=diff-triangle2-rasterization; TORCH=2.6.0; TV=0.21.0 ;;
  ts)     REPO=third_party/triangle-splatting;  RAST=diff-triangle-rasterization;  TORCH=2.4.0; TV=0.19.0 ;;
  *) echo "unknown VARIANT $VARIANT"; exit 2 ;;
esac
ENV=$PWD/.envs/$VARIANT; BUILD=$PWD/.envs/$VARIANT-build
export PATH=/wsu/el7/gnu9/9.1.0/root/usr/bin:/wsu/el7/cuda/12.4/bin:$PATH
export CUDA_HOME=/wsu/el7/cuda/12.4 CC=gcc CXX=g++
export TORCH_CUDA_ARCH_LIST="8.9;9.0"          # L40S (sm_89), H200 (sm_90)
export MAX_JOBS=$SLURM_CPUS_PER_TASK FORCE_CUDA=1
export CONDA_PKGS_DIRS=$PWD/.envs/pkgs PIP_CACHE_DIR=$PWD/.envs/pip-cache
echo "[setup] $VARIANT on $(hostname) $(date -Is); repo $(git -C $REPO rev-parse --short HEAD)"
gcc --version | head -1; nvcc --version | tail -1

module load python/3.7
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -x $ENV/bin/python ] || conda create -y -q -p $ENV -c conda-forge --override-channels python=3.11 pip
export PATH=$ENV/bin:$PATH
PIP="python -m pip"
$PIP install -q --only-binary :all: torch==$TORCH torchvision==$TV --index-url https://download.pytorch.org/whl/cu124
$PIP install -q --only-binary :all: "numpy<2" tqdm plyfile lpips mediapy "opencv-python<4.11" trimesh matplotlib
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# extensions already built are kept (REBUILD=1 forces a clean rebuild)
[ "${REBUILD:-0}" = 1 ] && rm -rf $BUILD
mkdir -p $BUILD && [ -d $BUILD/submodules ] || cp -r $REPO/submodules $BUILD/
python -c "import diff_triangle_rasterization" 2>/dev/null || $PIP install -q --no-build-isolation $BUILD/submodules/$RAST
python -c "import simple_knn._C" 2>/dev/null || $PIP install -q --no-build-isolation $BUILD/submodules/simple-knn

if [ $VARIANT = tsplus ]; then
  # pytorch3d at the commit TS+ pins (requirements.txt); TS+ imports knn_points from it (scene/triangle_model.py:30)
  $PIP install -q --only-binary :all: "cmake>=3.27" pybind11 tbb-devel==2021.13.1 iopath   # (fvcore: source-only, optional for pytorch3d)
  python -c "import pytorch3d" 2>/dev/null || $PIP install -q --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@5043d15361d16a7093b4b60572c5f730c6c83308"
  # gcc 9's libstdc++ headers break nvcc 12.4 on this code ("more than one instance of overloaded function swap",
  # <sstream>, job 43616714), and gcc 9 is the newest gcc on the Grid. So the Delaunay module is compiled with
  # conda-forge's gcc 12 (glibc 2.17 sysroot; nvcc 12.4 accepts gcc <= 13) as nvcc's host compiler. Its newer
  # libstdc++ is in $ENV/lib (the garden job puts that first on LD_LIBRARY_PATH).
  [ -x $ENV/bin/x86_64-conda-linux-gnu-g++ ] || conda install -y -q -p $ENV -c conda-forge --override-channels \
      gcc_linux-64=12 gxx_linux-64=12 sysroot_linux-64=2.17 "libstdcxx-ng>=12"
  export CC=$ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
  $CXX --version | head -1
  unset CONDA_PREFIX            # its CMakeLists takes nvcc from $CONDA_PREFIX/bin when set; use CUDA 12.4
  rm -rf $BUILD/cmake $BUILD/pkg
  # Metric3D (ViT-Large monocular normals, loaded by torch.hub in scene/dataset_readers.py:94). It needs
  # mmengine (Config) and, unguarded, mmcv 1.x's mmcv.utils (mono/utils/comm.py:8): mmcv 1.7.2 without compiled ops
  # (pure Python), built with setuptools<70 (its setup.py needs pkg_resources). xformers is optional there: not installed.
  $PIP install -q --only-binary :all: mmengine timm
  # Large Steps (Nicolet et al. 2021) for the Route A smoothing variants (scripts/tsplus_from_mesh.py --smooth largesteps);
  # pure Python plus cholespy's manylinux2014 wheel; --no-deps keeps numpy<2 and scipy as they are
  $PIP install -q --no-deps largesteps==0.2.2 cholespy==2.1.0
  MMCV_WITH_OPS=0 $PIP install -q --build-constraint envs/build_constraints_old_setuptools.txt mmcv==1.7.2
  # torch.hub would fetch Metric3D's moving main branch; a clone at a fixed commit in its cache folder is reused instead
  M3D=$PWD/ckpt/torch_home/hub/yvanyin_metric3d_main
  [ -d $M3D/.git ] || { rm -rf $M3D; git clone -q https://github.com/YvanYin/Metric3D.git $M3D; }
  git -C $M3D checkout -q eb5b6fac0dc155e4e52f576e304fbf11655ff339
  # Delaunay triangulation module (adapted from RadFoam), README "cmake -S . -B build ..."; out-of-tree build
  cmake -S $REPO -B $BUILD/cmake -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=$BUILD/pkg/triangulation \
        -Dpybind11_DIR=$(python -m pybind11 --cmakedir) \
        -DCMAKE_PREFIX_PATH="$ENV;$ENV/lib/python3.11/site-packages" \
        -DCMAKE_CUDA_ARCHITECTURES="89;90" -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
        -DCUDAToolkit_ROOT=$CUDA_HOME -DPython3_EXECUTABLE=$ENV/bin/python \
        -DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX -DCMAKE_CUDA_HOST_COMPILER=$CXX
  cmake --build $BUILD/cmake -j $MAX_JOBS
  cmake --install $BUILD/cmake
  ls -R $BUILD/pkg | head -20
fi
$PIP check || true
echo "[setup] done $(date -Is)"
