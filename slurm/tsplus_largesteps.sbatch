#!/bin/bash
#SBATCH --job-name=p2m-tsplus-largesteps
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Adds Large Steps (largesteps 0.2.2 + cholespy 2.1.0, as in slurm/ts_setup.sbatch) to the existing .envs/tsplus without
# rebuilding it. CPU node: the import check only (cholespy's CUDA solver is exercised by the Route A jobs).
source slurm/common.sh
TS=$PWD/.envs/tsplus
$TS/bin/python -m pip install -q --no-deps largesteps==0.2.2 cholespy==2.1.0
$TS/bin/python -c "import numpy, scipy, cholespy, largesteps; from largesteps.optimize import AdamUniform; \
from largesteps.geometry import compute_matrix; print('[largesteps] ok', largesteps.__file__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
$TS/bin/python -m pip check 2>&1 | tail -3 || true
