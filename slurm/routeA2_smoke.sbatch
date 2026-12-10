#!/bin/bash
#SBATCH --job-name=p2m-routeA2-smoke
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Smoke test of the Route A variants (scripts/tsplus_from_mesh.py) before the step 2 array: thingi_77949, the 12-view
# start mesh of the first Route A runs, 12 train views of data/scenes_r24 (with alpha masks), the 8 held-out views;
# 2,000 iterations, vertices free from 1,000 (no freeze), every variant path once. Checks: runs end, topology kept,
# curve written, random background composited (train PSNR at white background stays sane), Large Steps round trip.
source slurm/common.sh
ROOT=$PWD
TS=$ROOT/.envs/tsplus
tsp() (
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
D=outputs/tmp/smoke; s=thingi_77949
mkdir -p $D
python scripts/tsplus_prep.py --scene data/scenes_r24/$s --mesh outputs/${s}_g12k4fps/mesh/meshflow_s0.ply \
    --colors outputs/${s}_grid12r3/align/points_aligned.ply --out-scene $D/scene --out-init $D/init.npz \
    --train-ids 0,2,4,6,9,11,13,15,17,19,21,23 --test-scene data/scenes_heldout/$s
ls $D/scene/masks | wc -l
[ -d $D/scene/normals ] || tsp python scripts/tsplus_normals.py --scene $D/scene
for V in "E1:--lr_triangles_points_init 0" "bg:--random_background" "a:--random_background --smooth disp_lap" \
         "b:--random_background --smooth normal_only" "c:--random_background --smooth umbrella" \
         "ls:--random_background --smooth largesteps"; do
  n=${V%%:*}; FL=${V#*:}
  M=$D/run_$n; rm -rf $M; mkdir -p $M
  t0=$(date +%s)
  tsp python scripts/tsplus_from_mesh.py -s $ROOT/$D/scene -m $ROOT/$M --init_mesh $ROOT/$D/init.npz --eval -w \
      --iterations 2000 --test_iterations 2000 --curve_every 500 $FL 2>&1 | tr '\r' '\n' | { grep -vE "it/s|s/it|^\s*$" || true; } > $M/train.log \
    || { echo "$n FAILED"; tail -25 $M/train.log; continue; }
  echo "[smoke] $n $(( $(date +%s) - t0 )) s"
  grep "\[tsplus_from_mesh\]" $M/train.log
  python - <<PY
import json; r = json.load(open("$M/tsplus_run.json"))
print("  topology", r["topology_unchanged"], "max move %.4g" % r["max_vertex_move"], "bg", r["random_background"],
      "lambda", r["smooth_lambda"], "ls err", r["ls_roundtrip_max_err"])
for c in r["curve"]:
    print("  it %5d test %.2f train %.2f disp %.2e flipped %.4f grad_rms %s" % (c["iteration"], c["test_psnr"],
          c["train_psnr"], c["disp_mean"], c["flipped_frac"], c["grad_rms"]))
PY
done
echo "[job] done $(date -Is)"
