#!/bin/bash
#SBATCH --job-name=p2m-rigs
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Step 1 of the 10 Dec plan: the set B pipeline at 8 / 12 / 24 / 30 views, one array task per shape
# (configs/step5_shapes.txt), default config (VGGT fp32, known focal, TSDF, 1M points, camera alignment), protocol v1.
#   <s>_v8   data/scenes_r24, views 0,2,4,6,9,11,13,15            (2 rings x 4: the default rig)
#   <s>_v12  data/scenes_r24, + 17,19,21,23                         (3 rings x 4)
#   <s>_v24  data/scenes_r24, all 24                                 (3 rings x 8)
#   <s>_v30  data/scenes_r30, all 30                                 (3 rings x 10)
#   <s>_v24m2 as v24, with the TSDF default of 11 Dec (min_views 2; v24 ran with 1): a fresh VGGT pass (RIGS=v24m2)
# Per run: run_points (VGGT timing and GPU peak in points/tsdf.json), align, points_eval, score (ds_report.score_new:
# 1M points, exact-distance outliers, signed offset), then MeshFlow (seed 0, fp32) on an FPS pick of 4,096 points
# (<run>k4fps), the Route A start mesh. points/tsdf_mesh.ply is kept for its open boundary (scripts/rig_report.py).
source slurm/common.sh
SHAPES=(${SHAPES:-$(cat configs/step5_shapes.txt)})
i=${SHAPES[$SLURM_ARRAY_TASK_ID]}; s=thingi_$i
[[ $i == *_* ]] && s=$i                # a scene name (step 3: shapenet_<synset>_<id>; RIGS=v24)
for v in ${RIGS:-v8 v12 v24 v30}; do
  case $v in
    v8)  SC=data/scenes_r24/$s; IDS="0,2,4,6,9,11,13,15" ;;
    v12) SC=data/scenes_r24/$s; IDS="0,2,4,6,9,11,13,15,17,19,21,23" ;;
    v24|v24m2) SC=data/scenes_r24/$s; IDS=all ;;
    v30) SC=data/scenes_r30/$s; IDS=all ;;
  esac
  r=${s}_$v
  mkdir -p outputs/$r
  if [ ! -f outputs/$r/eval/signed_offset.json ]; then
    t0=$(date +%s)
    python scripts/run_points.py --images $SC/images_tex --run $r --view-ids $IDS > outputs/$r/run.log 2>&1 \
      || { echo "$r run_points FAILED"; tail -5 outputs/$r/run.log; continue; }
    python scripts/align.py --run $r --scene $SC | tail -1
    python scripts/points_eval.py --run $r --scene $SC | tail -1
    python -c "import sys; sys.path.insert(0, 'scripts'); from ds_report import score_new; \
r = score_new('$s', '_$v'); print('[score] $r CD %.3f out@0.02 %.1f offset %.4f' % (r['CD'], r['out@0.02'], r['offset']))"
    echo "[time] $r points+align+score $(( $(date +%s) - t0 )) s"
  fi
  if [ ! -f outputs/${r}k4fps/mesh/meshflow_s0.json ]; then
    python scripts/select4k.py --from $r --run ${r}k4fps --method fps | tail -1 &&
    python scripts/mesh_eval.py --points outputs/${r}k4fps/align/points_aligned.ply --scene $SC \
        --out outputs/${r}k4fps/mesh --seed 0 --dtype fp32 | tail -1 || echo "${r}k4fps MeshFlow FAILED"
  fi
done
echo "[job] done $(date -Is)"
