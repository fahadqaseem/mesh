#!/bin/bash
#SBATCH --job-name=p2m-shapenet-labels
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# 11 Dec plan, item 1: which material each training camera sees, for the ShapeNet colour-boundary test. Every step 3
# object (LIST, as slurm/shapenet_proc_render.sbatch reads it) is rendered again on the 24-view rig as part-index
# images (render_views.py --labels): data/scenes_r24/<s>/labels_tex. scripts/colour_boundary_check.py reads them for
# the material boundaries instead of a first ray hit, which picks arbitrarily among coincident faces of different
# materials (ShapeNet has many). --check-against renders each view as a photo in the same process too and compares
# it with the training photo: labels and photos resolve coincident faces alike only if they match.
# Also runs inside another job's allocation: srun --jobid=<id> --overlap bash slurm/shapenet_labels.sbatch
cd ~/mesh
mkdir -p logs
LIST=${LIST:-configs/shapenet_shapes.txt}
export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
echo "[job] ${SLURM_JOB_NAME:-labels} ${SLURM_JOB_ID:-} on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)"
while IFS=$'\t' read -r s src; do
  [ -n "$s" ] && [[ $s != \#* ]] || continue
  $PY scripts/render_views.py --mesh $src --up y --texture original --two-sided --preset grid --labels \
      --poses-name gt_cam_poses_labels.npy --out data/scenes_r24/$s/labels_tex --n 8 --elevations 20,50,-10 \
      --check-against data/scenes_r24/$s/images_tex || { echo "[render] $s FAILED"; exit 1; }
done < $LIST
$PY - "$LIST" <<'PYEOF' || exit 1
import sys
import numpy as np
for line in open(sys.argv[1]):
    s = line.split("\t")[0].strip()
    if not s or s.startswith("#"):
        continue
    a, b = np.load(f"data/scenes_r24/{s}/gt_cam_poses.npy"), np.load(f"data/scenes_r24/{s}/gt_cam_poses_labels.npy")
    err = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
    print(f"[check] {s}: {len(b)} poses, max difference to the photos' {err:.2e}")
    assert err < 1e-6, "labels rendered with other cameras"
PYEOF
echo "[job] done $(date -Is)"
