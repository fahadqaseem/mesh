#!/bin/bash
#SBATCH --job-name=p2m-heldout-rescore
#SBATCH --partition=galhp,gmsap
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# 11 Dec, step 3: score the finished ShapeNet runs again against the held-out photos in the training photos' draw
# order (slurm/shapenet_heldout_fix.sbatch). scripts/rescore_heldout.py swaps the runs' gt copies, TS+'s metrics.py
# (GPU: LPIPS) scores the saved renders again, eval.json takes the new numbers. Only runs whose copies differ are
# touched, so it can run again once the queue is empty. Also runs as: srun --jobid=<GPU job> --overlap bash <this>
cd ~/mesh
mkdir -p logs
ROOT=$PWD
R=${R:-outputs/routeA_shapenet}
TS=$ROOT/.envs/tsplus
tsp() (
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
PY=.envs/p2m/bin/python
echo "[job] ${SLURM_JOB_NAME:-heldout-rescore} ${SLURM_JOB_ID:-} on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)"
runs=$($PY -I scripts/rescore_heldout.py prepare --root $R) || exit 1
echo "[rescore] $(echo $runs | wc -w) runs to score again"
for M in $runs; do
  (cd third_party/triangle-splatting2 && tsp python metrics.py -m $ROOT/$M) > $M/rescore.log 2>&1 \
    || { echo "$M metrics FAILED"; tail -5 $M/rescore.log; continue; }
  $PY -I scripts/rescore_heldout.py finish $M
done
echo "[job] done $(date -Is)"
