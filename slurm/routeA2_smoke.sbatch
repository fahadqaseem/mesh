#!/bin/bash
#SBATCH --job-name=p2m-routeA2-smoke
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Smoke test of step 2 before the array: every variant path of scripts/tsplus_from_mesh.py, then the array's run-task
# steps (TS+ render.py + metrics.py on the held-out views, scripts/tsplus_mesh_eval.py) and scripts/routeA2_report.py on
# this folder. thingi_77949, the 12-view start mesh of the first Route A runs, 12 train views of data/scenes_r24 (with
# alpha masks), the 8 held-out views; 2,000 iterations, vertices free from 1,000 at TS+'s vertex lr (no freeze, no x0.1:
# folder names follow the array's variants, the flags are the smoke's). The patch-texture branch of the eval runs once on
# a copy of one run (code path only: that run has the procedural texture). ONLY="b E1bg" reruns just those variants.
# Run 1: job 43643607 (H200, reqp). Checks: runs end, topology kept, curve written, random background composited
# (train PSNR at white background stays sane), Large Steps round trip, eval and report run.
source slurm/common.sh
ROOT=$PWD
TS=$ROOT/.envs/tsplus
tsp() (
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
s=thingi_77949; R=outputs/tmp/smoke; D=$R/$s; SC=data/scenes_r24/$s
mkdir -p $D
[ -f $D/init_tsdf.npz ] || python scripts/tsplus_prep.py --scene $SC --mesh outputs/${s}_g12k4fps/mesh/meshflow_s0.ply \
    --colors outputs/${s}_grid12r3/align/points_aligned.ply --out-scene $D/scene --out-init $D/init_tsdf.npz \
    --train-ids 0,2,4,6,9,11,13,15,17,19,21,23 --test-scene data/scenes_heldout/$s
[ -d $D/scene/normals ] || tsp python scripts/tsplus_normals.py --scene $D/scene
ln -sfn init_tsdf.npz $D/init_gtref.npz                       # the report wants both starts: the same runs stand in
DONE=""
for V in "E1:--lr_triangles_points_init 0" "E1bg:--lr_triangles_points_init 0 --random_background" "E2:" \
         "E2bg:--random_background" "a05:--random_background --smooth disp_lap" \
         "b:--random_background --smooth normal_only" "c05:--random_background --smooth umbrella" \
         "ls3e2:--random_background --smooth largesteps"; do
  n=${V%%:*}; FL=${V#*:}; DONE="$DONE $n"
  [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $n "* ]] || continue
  M=$D/tsdf_$n; rm -rf $M; mkdir -p $M
  t0=$(date +%s)
  tsp python scripts/tsplus_from_mesh.py -s $ROOT/$D/scene -m $ROOT/$M --init_mesh $ROOT/$D/init_tsdf.npz --eval -w \
      --iterations 2000 --test_iterations 2000 --curve_every 500 $FL 2>&1 | tr '\r' '\n' | { grep -vE "it/s|s/it|^\s*$" || true; } > $M/train.log \
    || { echo "$n FAILED"; tail -25 $M/train.log; continue; }
  echo "[smoke] $n $(( $(date +%s) - t0 )) s"
  grep "\[tsplus_from_mesh\]" $M/train.log
  (cd third_party/triangle-splatting2 && tsp python $ROOT/scripts/tsplus_render.py --iteration -1 -m $ROOT/$M --skip_train --quiet \
      && tsp python metrics.py -m $ROOT/$M) > $M/render.log 2>&1 || { echo "  $n render/metrics FAILED"; tail -5 $M/render.log; }
  python scripts/tsplus_mesh_eval.py --run $M --init $D/init_tsdf.npz --scene $SC > $M/eval.log 2>&1 \
    && echo "  eval: $(tail -1 $M/eval.log | cut -c1-200)" || { echo "  $n eval FAILED"; tail -8 $M/eval.log; }
  ln -sfn tsdf_$n $D/gtref_$n
  python - <<PY
import json; r = json.load(open("$M/tsplus_run.json"))
print("  topology", r["topology_unchanged"], "max move %.4g" % r["max_vertex_move"], "bg", r["random_background"],
      "lambda", r["smooth_lambda"], "ls err", r["ls_roundtrip_max_err"], "solver", r.get("ls_solver"))
for c in r["curve"]:
    print("  it %5d test %.2f train %.2f disp %.2e flipped %.4f grad_rms %s" % (c["iteration"], c["test_psnr"],
          c["train_psnr"], c["disp_mean"], c["flipped_frac"], c["grad_rms"]))
PY
done
P=$R/patchcheck; rm -rf $P; mkdir -p $P; cp $D/tsdf_b/tsplus_mesh.npz $D/tsdf_b/tsplus_run.json $P/
python scripts/tsplus_mesh_eval.py --run $P --init $D/init_tsdf.npz --scene $SC --texture patches > $P/eval.log 2>&1 \
  && python -c "import json; print('[smoke] patch branch:', json.load(open('$P/eval.json')).get('colour_boundary'))" \
  || { echo "[smoke] patch branch FAILED"; tail -8 $P/eval.log; }
python scripts/routeA2_report.py --root $R --rig smoke --tokens 77949 --variants "$DONE" --out $R/report.md \
    --figdir $R/figures --summary $R/summary.json || echo "[smoke] report FAILED"
echo "[job] done $(date -Is)"
