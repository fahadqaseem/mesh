#!/bin/bash
# Submit step 2 of the 10 Dec plan (slurm/routeA2.sbatch): prep array -> run array -> report (CPU), with dependencies.
# Usage: RIG=v24 bash slurm/routeA2_submit.sh
#   optional: GPU_PARTITIONS (galhp,gmsap), TOKENS ("105924 697228 77949 105924p"), VARIANTS (all 12), PAR (runs at once, 8), AFTER (job the prep waits for)
#   QUEUE (a new folder): the runs go through a queue instead of a one-GPU-per-run array, WORKERS (4) at once on each
#   GPU, QUEUE_JOBS (3) jobs (slurm/routeA2_queue.sbatch; step 2's last 50 runs ran this way). DRY=1 prints the jobs.
#   NO_REPORT=1 submits no report job; otherwise REPORT_ARGS must name the report (--name, --date): routeA2_report.py's
#   defaults are step 2's file names (11 Dec).
set -euo pipefail
cd ~/mesh
: "${RIG:?set RIG to the rig chosen in step 1}"
TOK=(${TOKENS:-105924 697228 77949 105924p})
VAR=(${VARIANTS:-E1 E1bg E2 E2bg E2bgslow a05 a5 b c05 c5 ls3e2 ls3e3})
N=$(( ${#TOK[@]} * 2 * ${#VAR[@]} ))
export RIG TOKENS="${TOK[*]}" VARIANTS="${VAR[*]}"
DEP=""; [ -n "${AFTER:-}" ] && DEP="--dependency=afterok:$AFTER"
# GPU pool: L40S (galhp) or H200 (gmsap), whichever frees first; both take the gpu QOS (TS+ is built for sm_89 and sm_90)
G="--partition=${GPU_PARTITIONS:-galhp,gmsap} --qos=gpu --gres=gpu:1"
sb() { local label=$1; shift; if [ -n "${DRY:-}" ]; then echo "+ sbatch $*" >&2; echo "<$label>"; else sbatch "$@"; fi; }
P=$(sb prep --parsable $DEP $G --mem=40G --array=0-$(( ${#TOK[@]} - 1 )) --time=01:30:00 --export=ALL,MODE=prep slurm/routeA2.sbatch)
if [ -n "${QUEUE:-}" ]; then
  [ -e "$QUEUE" ] && { echo "queue folder $QUEUE exists already: give a new one" >&2; exit 1; }
  # the workers run a copy of slurm/routeA2.sbatch taken now: bash reads a script while it runs, so editing the file
  # during a run broke two runs of 11 Dec ("syntax error near unexpected token", after their evaluation had finished)
  [ -n "${DRY:-}" ] || { mkdir -p $QUEUE/todo; for i in $(seq 0 $(( N - 1 ))); do touch $QUEUE/todo/$i; done
                         cp slurm/routeA2.sbatch $QUEUE/routeA2.sbatch; }
  export QUEUE
  R=$(sb queue --parsable --dependency=afterok:$P --partition=${GPU_PARTITIONS:-galhp,gmsap} \
        --array=0-$(( ${QUEUE_JOBS:-3} - 1 )) --export=ALL slurm/routeA2_queue.sbatch)
  how="through the queue $QUEUE, ${QUEUE_JOBS:-3} jobs of ${WORKERS:-4} at a time"
else
  R=$(sb runs --parsable --dependency=afterok:$P $G --mem=24G --array=0-$(( N - 1 ))%${PAR:-8} --time=00:45:00 \
        --export=ALL,MODE=run slurm/routeA2.sbatch)
  how="${PAR:-8} at a time"
fi
if [ -n "${NO_REPORT:-}" ]; then          # e.g. extra runs whose report is made later by hand
  echo "[routeA2] rig $RIG: prep $P (${#TOK[@]} tasks), runs $R ($N runs, $how), no report"; exit 0
fi
[ -n "${REPORT_ARGS:-}" ] || { echo "set REPORT_ARGS (--name, --date): the defaults would overwrite step 2's report" >&2; exit 1; }
Q=$(sb report --parsable --dependency=afterany:$R --job-name=p2m-routeA2-report --partition=mdtp --exclude=mdt25 --qos=primary \
      --cpus-per-task=4 --mem=32G --time=01:00:00 --output=logs/%x-%j.out --export=ALL,MODE=report \
      --wrap "bash slurm/routeA2.sbatch")
echo "[routeA2] rig $RIG: prep $P (${#TOK[@]} tasks), runs $R ($N runs, $how), report $Q"
