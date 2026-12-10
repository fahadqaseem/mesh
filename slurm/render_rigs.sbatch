#!/bin/bash
#SBATCH --job-name=p2m-render-rigs
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Camera rigs of the 10 Dec plan (step 1), one array task per set B shape (configs/step5_shapes.txt), on a CPU node with
# pyrender + OSMesa (.envs/render), --preset grid: the settings that reproduce the Mac renders on OSMesa (518 px,
# yfov 40, radius 3, white background, procedural texture seed 0, light 9 / ambient 0.9, 3x3 supersampling), plus alpha:
#   data/scenes_r24/<s>     24 views: 8 per ring at 20, 50, -10 deg (the data/scenes_low rig, rendered again here so
#                           that 8 / 12 / 24 views, all subsets of it, come from the same renderer as 30)
#   data/scenes_r30/<s>     30 views: 10 per ring, same rings
#   data/scenes_heldout/<s>  8 held-out views no run trains on: 4 per ring at 35 and 5 deg, azimuths +10 deg
# TEXTURE=patches SHAPES=105924 renders the hard-edged colour version into images_patch (step 2).
cd ~/mesh
mkdir -p logs
SHAPES=(${SHAPES:-$(cat configs/step5_shapes.txt)})
i=${SHAPES[$SLURM_ARRAY_TASK_ID]}; s=thingi_$i
TEXTURE=${TEXTURE:-procedural}
IMG=images_tex; [ "$TEXTURE" = patches ] && IMG=images_patch
RIGS=${RIGS:-"r24 r30 heldout"}
export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
echo "[job] $SLURM_JOB_NAME ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty); $s $TEXTURE"
for rig in $RIGS; do
  case $rig in
    r24) A="--n 8 --elevations 20,50,-10" ;;
    r30) A="--n 10 --elevations 20,50,-10" ;;
    heldout) A="--n 4 --elevations 35,5 --azimuth-offset 10" ;;
  esac
  out=data/scenes_$rig/$s/$IMG
  if [ -f $out/render.json ]; then echo "$out done already"; continue; fi
  t0=$(date +%s)
  $PY scripts/render_views.py --mesh data/gt/$s.stl --out $out --texture $TEXTURE --seed 0 --masks --preset grid $A || { echo "$out FAILED"; continue; }
  echo "[render] $s $rig: $(( $(date +%s) - t0 )) s"
done
echo "[job] done $(date -Is)"
