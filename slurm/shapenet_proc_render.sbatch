#!/bin/bash
#SBATCH --job-name=p2m-shapenet-proc
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# 11 Dec plan, item 1: the control of the ShapeNet colour-boundary test. Every step 3 object (LIST, scene name and
# source file per line, written by slurm/shapenet_prep.sbatch) rendered again with the procedural texture (smooth
# colour waves, no colour edges) on the same rigs: data/scenes_r24/<s>/images_proc (24 views) and
# data/scenes_heldout/<s>/images_proc (8 held-out views), with alpha masks; the scene's gt files are left alone
# (--poses-name gt_cam_poses_proc.npy). Route A tokens <s>+proc then train on them (slurm/routeA2.sbatch).
cd ~/mesh
mkdir -p logs
LIST=${LIST:-configs/shapenet_shapes.txt}
export PYOPENGL_PLATFORM=osmesa
PY=.envs/render/bin/python
echo "[job] $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)"
while IFS=$'\t' read -r s src; do
  [ -n "$s" ] && [[ $s != \#* ]] || continue
  common="--mesh $src --up y --texture procedural --refine edges --two-sided --preset grid --masks --poses-name gt_cam_poses_proc.npy"
  $PY scripts/render_views.py $common --out data/scenes_r24/$s/images_proc --n 8 --elevations 20,50,-10 &&
  $PY scripts/render_views.py $common --out data/scenes_heldout/$s/images_proc --n 4 --elevations 35,5 --azimuth-offset 10 \
    || { echo "[render] $s FAILED"; exit 1; }
done < $LIST
# Route A's prep reads gt_cam_poses.npy: the control is fair only if the procedural renders used the same cameras
$PY - "$LIST" <<'PYEOF' || exit 1
import sys
import numpy as np
for line in open(sys.argv[1]):
    s = line.split("\t")[0].strip()
    if not s or s.startswith("#"):
        continue
    for root in ("data/scenes_r24", "data/scenes_heldout"):
        a, b = np.load(f"{root}/{s}/gt_cam_poses.npy"), np.load(f"{root}/{s}/gt_cam_poses_proc.npy")
        err = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
        print(f"[check] {root}/{s}: {len(b)} poses, max difference to the original renders' {err:.2e}")
        assert err < 1e-6, "procedural renders used other cameras"
PYEOF
echo "[job] done $(date -Is)"
