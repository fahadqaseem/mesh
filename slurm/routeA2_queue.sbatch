#!/bin/bash
#SBATCH --job-name=p2m-routeA2q
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Step 2 runs (run mode of slurm/routeA2.sbatch) from a shared queue: one file per run index in $QUEUE/todo. Each job
# keeps WORKERS runs going on its one GPU and claims the next index (an atomic rename into $QUEUE/taken) as soon as
# one finishes, until the queue is empty or fewer than MARGIN_MIN of its BUDGET_MIN minutes are left. A job that gets
# a GPU therefore keeps it (packed jobs of 4 runs lost the GPU to higher-priority jobs between batches, 10 Dec 13:18),
# and every job that gets a GPU takes a share. One TS+ run keeps an L40S about half busy; 4 at once finish about
# 1.5x faster than one after another. Finished runs move to $QUEUE/done; a failed run stays in $QUEUE/taken.
# Needs RIG, TOKENS, VARIANTS (and OUTROOT, ITERS if not the defaults) and QUEUE in the environment.
cd ~/mesh
mkdir -p logs
Q=${QUEUE:?set QUEUE to the queue folder}
mkdir -p $Q/taken $Q/done
W=${WORKERS:-4}
DEADLINE=$(( $(date +%s) + ${BUDGET_MIN:-170} * 60 ))
MARGIN=$(( ${MARGIN_MIN:-20} * 60 ))
tag="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
RUNNER=$Q/routeA2.sbatch     # the copy routeA2_submit.sh took (queues made before 11 Dec 01:00 have none)
[ -f $RUNNER ] || RUNNER=slurm/routeA2.sbatch
echo "[job] $SLURM_JOB_NAME $tag on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD); $W workers ($RIG); runs $RUNNER"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

claim() {   # print the claimed run index, or nothing when the queue is empty
  local f
  for f in $(ls $Q/todo 2>/dev/null | sort -n); do
    mv $Q/todo/$f $Q/taken/$f 2>/dev/null && { echo $f; return; }
  done
}

worker() {
  local idx
  while [ $(( DEADLINE - $(date +%s) )) -gt $MARGIN ]; do
    idx=$(claim)
    [ -n "$idx" ] || break
    echo "[worker $1] run $idx started $(date +%T)"
    if SLURM_ARRAY_TASK_ID=$idx MODE=run bash $RUNNER > logs/p2m-routeA2-run$idx-$tag.out 2>&1; then
      mv $Q/taken/$idx $Q/done/$idx
      echo "[worker $1] run $idx done $(date +%T): $(grep '\[tsplus_mesh_eval\]' logs/p2m-routeA2-run$idx-$tag.out | cut -c1-160)"
    else
      echo "[worker $1] run $idx FAILED: logs/p2m-routeA2-run$idx-$tag.out"
    fi
  done
}

for w in $(seq 1 $W); do worker $w & sleep 2; done
wait
echo "[job] done $(date -Is); queue: $(ls $Q/todo | wc -l) to do, $(ls $Q/taken | wc -l) taken, $(ls $Q/done | wc -l) done"
