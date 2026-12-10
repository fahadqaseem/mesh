#!/bin/bash
#SBATCH --job-name=p2m-routeA2p
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Several run-mode tasks of slurm/routeA2.sbatch at once on one GPU. One TS+ run of these scenes keeps an L40S about
# half busy (a single CPU-bound Python process, 1.1 GB of GPU memory) and peaks at 1.8 GB of RAM, so PACK runs share
# a GPU; used on 10 Dec when only one GPU of galhp / gmsap was free. Per-run wall time and the nvidia-smi memory trace
# of a packed run include the other runs on the GPU (train time and torch's own peak do not).
# TASKS = run indices of slurm/routeA2.sbatch (MODE=run); array index k runs TASKS[k*PACK ... k*PACK+PACK-1].
# Needs RIG, TOKENS, VARIANTS (and OUTROOT, ITERS if not the defaults) in the environment, as routeA2_submit.sh exports.
cd ~/mesh
mkdir -p logs
T=(${TASKS:?set TASKS to the run indices})
P=${PACK:-4}
k=${SLURM_ARRAY_TASK_ID:-0}
MINE=("${T[@]:$((k * P)):$P}")
echo "[job] $SLURM_JOB_NAME ${SLURM_ARRAY_JOB_ID}_${k} on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD); runs ${MINE[*]} ($RIG)"
pids=()
for idx in "${MINE[@]}"; do
  SLURM_ARRAY_TASK_ID=$idx MODE=run bash slurm/routeA2.sbatch > logs/p2m-routeA2-run$idx-${SLURM_ARRAY_JOB_ID}.out 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=$((fail + 1)); done
for idx in "${MINE[@]}"; do tail -2 logs/p2m-routeA2-run$idx-${SLURM_ARRAY_JOB_ID}.out | sed "s/^/[run $idx] /"; done
echo "[job] done $(date -Is); failed runs: $fail"
[ $fail -eq 0 ]
