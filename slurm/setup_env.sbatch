#!/bin/bash
#SBATCH --job-name=p2m-setup-env
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Build (or update) the pipeline conda env at ~/mesh/.envs/p2m (CPU job: conda's solver needs more RAM than the
# VS Code node has). Own prefix and package cache: nothing shared with ~/.conda or other projects.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.7
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV=$PWD/.envs/p2m
export CONDA_PKGS_DIRS=$PWD/.envs/pkgs PIP_CACHE_DIR=$PWD/.envs/pip-cache
[ -x $ENV/bin/python ] || conda create -y -q -p $ENV -c conda-forge --override-channels python=3.11 pip
$ENV/bin/python -c "import open3d" 2>/dev/null ||      # the classic solver takes ~15 min: skip when already there
  conda install -y -q -p $ENV -c conda-forge --override-channels open3d=0.20.0 "numpy<2.3" scipy matplotlib
PIP="$ENV/bin/python -m pip"
$PIP install -q --only-binary :all: torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# omegaconf 2.3 needs antlr4-python3-runtime 4.9.x, which exists only as an sdist (pure Python, nothing compiled)
$PIP install -q antlr4-python3-runtime==4.9.3
$PIP install -q --only-binary :all: -r envs/p2m_requirements.txt
$PIP install -q --no-deps -e third_party/vggt       # its pyproject pins torch 2.3.1 / numpy 1.26.1: keep ours
$PIP install -q --no-deps -e .
# load open3d at interpreter start (exit segfault on glibc 2.17 otherwise; see the file)
cp envs/p2m_sitecustomize.py $ENV/lib/python3.11/site-packages/sitecustomize.py
$PIP check || true
$ENV/bin/python - <<'PY'
import importlib
for m in ["photo2mesh", "open3d", "torch", "torchvision", "numpy", "scipy", "trimesh", "diffusers", "omegaconf", "einops", "vggt"]:
    mod = importlib.import_module(m)
    print(f"{m:12s} {getattr(mod, '__version__', 'ok')}")
PY
$ENV/bin/python -m pytest -q tests
