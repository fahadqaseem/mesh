#!/bin/bash
#SBATCH --job-name=p2m-tsdf-mv
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
# 11 Dec plan, item 4 (for the next round; step 3's pipeline stays as it is): the 24-view TSDF fused with min_views 1, 2
# and 3, one array task per set B shape (configs/step5_shapes.txt).
# The 24-view runs of step 1 kept no depth maps (scripts/run_points.py saves raw.npz only with --keep-raw), so VGGT runs
# once per shape with --keep-raw (<s>_v24mv1: the default settings, i.e. a rerun of <s>_v24) and min_views 2 and 3 are
# fused from that same VGGT pass (--reuse-raw --raw-from <s>_v24mv1): the three runs differ only in the fusion.
# Per run: align, points_eval, score (ds_report.score_new), then MeshFlow (seed 0, fp32) on an FPS pick of 4,096 points
# (<run>k4fps), the Route A start mesh. Report: scripts/tsdf_minviews_report.py.
# Submit: sbatch --partition=galhp,gmsap --gres=gpu:1 --array=0-11 slurm/tsdf_minviews.sbatch
source slurm/common.sh
SHAPES=(${SHAPES:-$(cat configs/step5_shapes.txt)})
i=${SHAPES[$SLURM_ARRAY_TASK_ID]}; s=thingi_$i; SC=data/scenes_r24/$s
for mv in 1 2 3; do
  r=${s}_v24mv$mv
  mkdir -p outputs/$r
  T="tsdf={mv_rel: 0.0, voxel_frac: 0.005, trunc_vox: 6, min_views: $mv, min_part: 0.01, n_points: 1000000}"
  if [ ! -f outputs/$r/eval/signed_offset.json ]; then
    if [ $mv = 1 ]; then RAW="--keep-raw"; else RAW="--reuse-raw --raw-from ${s}_v24mv1"; fi
    t0=$(date +%s)
    python scripts/run_points.py --images $SC/images_tex --run $r --view-ids all $RAW --set "$T" > outputs/$r/run.log 2>&1 \
      || { echo "$r run_points FAILED"; tail -5 outputs/$r/run.log; continue; }
    python scripts/align.py --run $r --scene $SC | tail -1
    python scripts/points_eval.py --run $r --scene $SC | tail -1
    python -c "import sys; sys.path.insert(0, 'scripts'); from ds_report import score_new; \
r = score_new('$s', '_v24mv$mv'); print('[score] $r CD %.3f out@0.02 %.1f offset %.4f' % (r['CD'], r['out@0.02'], r['offset']))"
    echo "[time] $r points+align+score $(( $(date +%s) - t0 )) s"
  fi
  if [ ! -f outputs/${r}k4fps/mesh/meshflow_s0.json ]; then
    python scripts/select4k.py --from $r --run ${r}k4fps --method fps | tail -1 &&
    python scripts/mesh_eval.py --points outputs/${r}k4fps/align/points_aligned.ply --scene $SC \
        --out outputs/${r}k4fps/mesh --seed 0 --dtype fp32 | tail -1 || echo "${r}k4fps MeshFlow FAILED"
  fi
done
echo "[job] done $(date -Is)"
