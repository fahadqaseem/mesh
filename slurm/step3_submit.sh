#!/bin/bash
# Step 3 of the 10 Dec plan, GPU part, once slurm/shapenet_prep.sbatch has rendered the picked ShapeNet objects:
# the pipeline on the 24-view rig (slurm/rigs.sbatch, one array task per scene), then Route A with E1, E1bg, the
# best variant of step 2 and a5 (EXTRA) (slurm/routeA2_submit.sh: prep -> runs -> report), in its own output folder and report
# (docs/results/<date>_routeA_shapenet.md; its before/after figure shows step 2's best variant, `--best`).
# E1bg is the frozen run with the same random background as the best variant (its fair baseline; E1's white
# background hides leftover triangles, step 2).
# Usage: bash slurm/step3_submit.sh          DRY=1 prints what would be submitted
#   optional: LIST (configs/shapenet_shapes.txt, scene names in the first column), BEST (default: "best" in
#   outputs/routeA2_summary.json), OUTROOT (outputs/routeA_shapenet), DATE (today), PAR (runs at once, 8),
#   GPU_PARTITIONS (galhp,gmsap), EXTRA (a5: also step 2's runner-up by the rule, the weak Laplacian of the
#   displacement, ahead of the best (c5) on the object in 6 of 6 runs and behind it only on leftover triangles; the
#   figure still shows BEST; EXTRA= skips it), QUEUE (Route A runs through a queue, 4 per GPU, QUEUE_JOBS jobs (3):
#   GPUs were scarce on 10 Dec; QUEUE= gives one GPU per run instead)
set -euo pipefail
cd ~/mesh
LIST=${LIST:-configs/shapenet_shapes.txt}
SC=($(grep -v '^#' "$LIST" | cut -f1))
[ ${#SC[@]} -gt 0 ] || { echo "no scenes in $LIST"; exit 1; }
for s in "${SC[@]}"; do
  for d in data/scenes_r24/$s data/scenes_heldout/$s data/scenes/$s/gt_normalized.ply; do
    [ -e "$d" ] || { echo "missing $d: run slurm/shapenet_prep.sbatch first"; exit 1; }
  done
done
if [ -z "${BEST:-}" ]; then
  [ -f outputs/routeA2_summary.json ] || { echo "no outputs/routeA2_summary.json (step 2's report): set BEST"; exit 1; }
  BEST=$(.envs/p2m/bin/python -c "import json; print(json.load(open('outputs/routeA2_summary.json')).get('best') or '')")
  [ -n "$BEST" ] || { echo "step 2 found no best variant (outputs/routeA2_summary.json): set BEST"; exit 1; }
fi
DATE=${DATE:-$(date +%F)}
G="--partition=${GPU_PARTITIONS:-galhp,gmsap} --qos=gpu --gres=gpu:1"
export SHAPES="${SC[*]}" RIGS=v24
if [ -n "${DRY:-}" ]; then
  echo "+ SHAPES=\"$SHAPES\" RIGS=$RIGS sbatch --parsable $G --array=0-$(( ${#SC[@]} - 1 )) slurm/rigs.sbatch"
  PIPE=DRY
else
  PIPE=$(sbatch --parsable $G --array=0-$(( ${#SC[@]} - 1 )) --export=ALL slurm/rigs.sbatch)
fi
V="E1 E1bg $BEST"; for x in ${EXTRA-a5}; do [[ " $V " == *" $x "* ]] || V="$V $x"; done
export QUEUE=${QUEUE-$PWD/outputs/routeA_shapenet_queue_$(date +%m%d_%H%M)}
export RIG=v24 TOKENS="${SC[*]}" VARIANTS="$V" OUTROOT=${OUTROOT:-outputs/routeA_shapenet} AFTER=$PIPE \
       REPORT_ARGS="--name routeA_shapenet --date $DATE --best $BEST" \
       REPORT_TITLE="Route A on ShapeNet: vertices frozen vs the best variant of step 2"
[ -n "${DRY:-}" ] && echo "+ RIG=$RIG TOKENS=\"$TOKENS\" VARIANTS=\"$VARIANTS\" OUTROOT=$OUTROOT AFTER=$AFTER QUEUE=$QUEUE
  REPORT_ARGS=\"$REPORT_ARGS\" REPORT_TITLE=\"$REPORT_TITLE\" bash slurm/routeA2_submit.sh"
bash slurm/routeA2_submit.sh     # with DRY it only prints its sbatch lines
echo "[step3] pipeline $PIPE (${#SC[@]} scenes, v24), then Route A ($VARIANTS) -> docs/results/${DATE}_routeA_shapenet.md"
