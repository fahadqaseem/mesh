#!/bin/bash
#SBATCH --job-name=p2m-cleanup
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# 11 Dec plan, item 5: "a5 + clean-up" (and c5) as a Route A variant. For every run in RUNS (default: the a5 and c5
# runs of outputs/routeA2): scripts/export_cleanup.py prepare (CPU part: drop zero-area faces and pieces under 1% of the
# area, score the cleaned mesh, write <run>/clean, a TS+ model dir with only the kept triangles), then TS+'s render.py
# and metrics.py on <run>/clean (the held-out views, as for the run itself), then export_cleanup.py score.
source slurm/common.sh
ROOT=$PWD
TS=$ROOT/.envs/tsplus
tsp() (
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
RUNS=(${RUNS:-$(ls -d outputs/routeA2/*/tsdf_a5 outputs/routeA2/*/gtref_a5 outputs/routeA2/*/tsdf_c5 outputs/routeA2/*/gtref_c5)})
python scripts/export_cleanup.py prepare --runs "${RUNS[@]}" || { echo "prepare FAILED"; exit 1; }
for r in "${RUNS[@]}"; do
  [ -d $r/clean ] || continue
  (cd third_party/triangle-splatting2 && tsp python $ROOT/scripts/tsplus_render.py --iteration -1 -m $ROOT/$r/clean --skip_train --quiet \
      && tsp python metrics.py -m $ROOT/$r/clean) > $r/clean/render.log 2>&1 || { echo "$r render/metrics FAILED"; tail -5 $r/clean/render.log; }
done
python scripts/export_cleanup.py score --runs "${RUNS[@]}"
echo "[job] done $(date -Is)"
