#!/bin/bash
#SBATCH --job-name=p2m-connrepair
#SBATCH --partition=galhp,gmsap
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Plan of 11 Dec, second part, item B: e5nf's final vertices on thingi_105924 (patch photos and the procedural control,
# both starts) with the connectivity repaired and V fixed (scripts/connectivity_repair.py: edge flips, ball pivoting),
# each repaired copy rendered on the 8 held-out views by TS+'s render.py + metrics.py as the runs themselves were
# (slurm/routeA2.sbatch, MODE=run), then scored (scripts/connectivity_repair_eval.py). The repair and the scoring are
# CPU work; the GPU is for the renders.
cd ~/mesh
mkdir -p logs
export SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$HOME/mesh}
source slurm/common.sh
ROOT=$PWD
TS=$ROOT/.envs/tsplus
tsp() (   # run a command in the TS+ env (as slurm/routeA2.sbatch)
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
OUT=${OUT:-outputs/connectivity_repair}
RUNS=$(for t in thingi_105924_patch thingi_105924; do for s in tsdf gtref; do echo -n "outputs/routeA2/$t/${s}_e5nf "; done; done)
echo "[job] $SLURM_JOB_NAME ${SLURM_JOB_ID:-} on $(hostname) at $(date -Is)"
python scripts/connectivity_repair.py --runs $RUNS --out $OUT || exit 1
for d in $OUT/*/*_e5nf-*; do
  (cd third_party/triangle-splatting2 && tsp python $ROOT/scripts/tsplus_render.py --iteration -1 -m $ROOT/$d --skip_train --quiet \
      && tsp python metrics.py -m $ROOT/$d) > $d/render.log 2>&1 && echo "[render] $d $(grep -o 'PSNR.*' $d/render.log | tail -1)" \
    || { echo "[render] $d FAILED"; tail -5 $d/render.log; }
done
python scripts/connectivity_repair_eval.py --root outputs/routeA2 --repaired $OUT --json $OUT/summary.json \
    --out docs/results/2026-12-11_connectivity_repair.md
echo "[job] done $(date -Is)"
