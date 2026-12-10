#!/bin/bash
#SBATCH --job-name=p2m-shapenet-prep
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Step 3 of the 10 Dec plan, data side (CPU), once Fahad's Hugging Face access to ShapeNet/ShapeNetCore is approved:
#   download  the candidate synsets (pinned revision) into data/shapenet_raw and unzip them. This is the only job that
#             downloads (data, not weights): it does not source slurm/common.sh, whose HF_HUB_OFFLINE=1 and local
#             HF_HOME keep every other job offline; the token is Fahad's (~/.cache/huggingface/token).
#   screen    scripts/shapenet_screen.py on PER_SYNSET random models per synset -> outputs/shapenet_screen/
#             (screen.csv, contact sheets, pick.txt by the rule in docs/decisions.md, 10 Dec)
#   render    scripts/prep_dataset.py --ids pick.txt: the 24-view rig (data/scenes_r24/<scene>) and the 8 held-out views
#             (data/scenes_heldout/<scene>), --preset grid, alpha masks, own materials, faces two-sided; appends the
#             objects to configs/eval_exclusion_shapenet.txt
# Usage: sbatch slurm/shapenet_prep.sbatch   (STAGES="screen render" to skip the download; SYNSETS, PER_SYNSET, PICK
# override; PICK=<file> renders that list instead of the screen's pick.txt)
cd ~/mesh
mkdir -p logs
SYNSETS=(${SYNSETS:-03467517 03642806 04225987 04099429 03948459 02942699 02828884 03636649 03797390 03325088})
STAGES=${STAGES:-"download screen render"}
REV=73b692a98ee796df2f64511e0cbd4a8af2c20b27          # ShapeNet/ShapeNetCore on Hugging Face, last modified 2026-09-08
RAW=${RAW:-data/shapenet_raw}
OUT=${OUT:-outputs/shapenet_screen}
PICK=${PICK:-$OUT/pick.txt}
SC24=${SC24:-data/scenes_r24}; SCHELD=${SCHELD:-data/scenes_heldout}       # overridable for tests on stand-ins
EXCL=${EXCL:-configs/eval_exclusion_shapenet.txt}; LIST=${LIST:-configs/shapenet_shapes.txt}
echo "[job] $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty); stages: $STAGES; synsets: ${SYNSETS[*]}"
set -o pipefail

if [[ $STAGES == *download* ]]; then
  unset HF_HUB_OFFLINE HF_HOME
  mkdir -p $RAW
  for s in "${SYNSETS[@]}"; do
    if [ -d $RAW/$s ]; then echo "[download] $s unzipped already"; continue; fi
    t0=$(date +%s)
    .envs/p2m/bin/hf download ShapeNet/ShapeNetCore $s.zip --repo-type dataset --revision $REV --local-dir $RAW \
      || { echo "[download] $s FAILED (access approved? hf auth whoami)"; exit 1; }
    unzip -q -o $RAW/$s.zip -d $RAW && rm -f $RAW/$s.zip || { echo "[download] $s: unzip FAILED"; exit 1; }
    echo "[download] $s: $(ls $RAW/$s | wc -l) models, $(( $(date +%s) - t0 )) s"
  done
fi

export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
if [[ $STAGES == *screen* ]]; then
  $PY scripts/shapenet_screen.py --root $RAW --synsets "$(IFS=,; echo "${SYNSETS[*]}")" --per-synset ${PER_SYNSET:-80} \
      --out $OUT || { echo "[screen] FAILED"; exit 1; }
fi

if [[ $STAGES == *render* ]]; then
  [ -s $PICK ] || { echo "[render] no objects in $PICK"; exit 1; }
  $PY scripts/prep_dataset.py --dataset shapenet --root $RAW --ids $PICK --scenes $SC24 --exclusion-list $EXCL --list-file $LIST \
      --render-args "--preset grid --masks --n 8 --elevations 20,50,-10" &&
  $PY scripts/prep_dataset.py --dataset shapenet --root $RAW --ids $PICK --scenes $SCHELD --exclusion-list $EXCL --list-file $LIST \
      --render-args "--preset grid --masks --n 4 --elevations 35,5 --azimuth-offset 10" \
      || { echo "[render] FAILED"; exit 1; }
  SCN=${SCN:-data/scenes}          # point scoring (equal_count.py, conf_report.py) reads <SCN>/<scene>/gt_normalized.ply
  mkdir -p $SCN
  for n in $(cut -f1 $LIST); do [ -e $SCN/$n ] || ln -s "$PWD/$SC24/$n" $SCN/$n; done
  echo "[render] scenes: $(cut -f1 $LIST | tr '\n' ' ')"
fi
echo "[job] done $(date -Is)"
