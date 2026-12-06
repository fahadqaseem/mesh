#!/bin/bash
#SBATCH --job-name=p2m-setb-points
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Set B reproduction on the Grid (step 4 of the 6 Dec plan), protocol v1, default config (VGGT fp32, known focal,
# TSDF, 1M points, camera alignment), one process per run:
#   (a) <s>_grid8:    data/scenes/<s>,     default 8 views (0,2,4,6,9,11,13,15)        = Mac <s>_dense
#   (b) <s>_grid12r3: data/scenes_low/<s>, 12 views over three rings (+17,19,21,23)   = Mac <s>_v12r3
# Each cloud is scored like the 19 Nov report (scripts/ds_report.py score_new: 1M points, protocol v1 + exact-distance
# outliers + signed offset). Then scripts/grid_compare.py compares every shape with outputs/mac_ref/.
# SHAPES="84620" to run a subset (default: configs/step5_shapes.txt).
source slurm/common.sh
SHAPES=${SHAPES:-$(cat configs/step5_shapes.txt)}
for i in $SHAPES; do
  s=thingi_$i
  for v in grid8 grid12r3; do
    r=${s}_$v
    if [ $v = grid8 ]; then SC=data/scenes/$s; IDS="0,2,4,6,9,11,13,15"; else SC=data/scenes_low/$s; IDS="0,2,4,6,9,11,13,15,17,19,21,23"; fi
    if [ -f outputs/$r/eval/equal_count.json ]; then echo "$r done already"; continue; fi
    mkdir -p outputs/$r
    python scripts/run_points.py --images $SC/images_tex --run $r --view-ids $IDS > outputs/$r/run.log 2>&1 \
      || { echo "$r run_points FAILED"; tail -5 outputs/$r/run.log; continue; }
    python scripts/align.py --run $r --scene $SC | tail -1
    python scripts/points_eval.py --run $r --scene $SC | tail -1
    python -c "import sys; sys.path.insert(0, 'scripts'); from ds_report import score_new; \
r = score_new('$s', '_$v'); print('[score] $r CD %.3f out@0.02 %.1f offset %.4f' % (r['CD'], r['out@0.02'], r['offset']))"
    rm -f outputs/$r/points/tsdf_mesh.ply                       # regenerable, ~20 MB each
  done
done
python scripts/grid_compare.py --out docs/results/2026-12-06_setb_grid_vs_mac.md
