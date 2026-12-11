#!/bin/bash
#SBATCH --job-name=p2m-heldout-fix
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
# 11 Dec, step 3: ShapeNet held-out photos that agree with the training photos. The held-out views
# (data/scenes_heldout/<s>/images_tex) were rendered by another process than the training views, and pyrender resolves
# coinciding faces of different materials by a per-process draw order: the guitar's headstocks are red in the training
# photos and black in the held-out ones, the laptop's palm rest grey and yellow. scripts/shapenet_consistent_heldout.py
# recovers the training draw order from labels_tex and renders the held-out views with it (old ones in images_tex_v1),
# then the copies in the prepared scene (outputs/routeA_shapenet/<s>/scene/test/heldout_XXX.png) are replaced.
# One object per array task (LIST line = task id). Also runs as: srun --jobid=<id> --overlap bash <this> with TASK=<i>.
cd ~/mesh
mkdir -p logs
LIST=${LIST:-configs/shapenet_shapes.txt}
TASK=${TASK:-${SLURM_ARRAY_TASK_ID:-0}}
export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
s=$(grep -v '^#' $LIST | sed -n "$((TASK + 1))p" | cut -f1)
[ -n "$s" ] || { echo "no line $TASK in $LIST"; exit 0; }
echo "[job] ${SLURM_JOB_NAME:-heldout-fix} ${SLURM_JOB_ID:-} task $TASK ($s) on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)"
$PY scripts/shapenet_consistent_heldout.py --scene data/scenes_r24/$s --heldout data/scenes_heldout/$s || exit 1
scene=outputs/routeA_shapenet/$s/scene
if [ -d $scene/test ]; then
  for f in data/scenes_heldout/$s/images_tex/view_*.png; do
    i=$(basename $f .png); i=${i#view_}
    [ -f $scene/test/heldout_$i.png ] || continue
    cp $f $scene/test/.heldout_$i.png.tmp && mv -f $scene/test/.heldout_$i.png.tmp $scene/test/heldout_$i.png
  done
  echo "[copy] $scene/test: held-out photos replaced"
fi
echo "[job] done $(date -Is)"
