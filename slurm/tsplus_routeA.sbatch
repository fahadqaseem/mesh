#!/bin/bash
#SBATCH --job-name=p2m-tsplus-routeA
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
# Route A (Prof. Zhong, 7 Dec): Triangle Splatting+ started from a MeshFlow mesh, topology fixed
# (docs/ts_plus_meshflow_adapter.md). Per shape, on the 12-view three-ring rig (data/scenes_low), GT render cameras:
#   1. MeshFlow start meshes (p2m env, fp32, seed 0), each from an FPS pick of exactly 4,096 points:
#        tsdf : the 12-view TSDF cloud of the Grid set B run (<s>_grid12r3)   -> outputs/<s>_g12k4fps/mesh/meshflow_s0.ply
#        gtref: 200k clean GT surface samples (reference, oracle input)       -> outputs/<s>_gtk4fps/mesh/meshflow_s0.ply
#   2. Blender-format scene (12 train = the pipeline views, 12 held out) and the cleaned start meshes, coloured from
#      the TSDF cloud (scripts/tsplus_prep.py); Metric3D normals of the train views (scripts/tsplus_normals.py).
#   3. Runs (scripts/tsplus_from_mesh.py, TS+ defaults otherwise): E1 frozen vertices (--lr_triangles_points_init 0),
#      E2 vertices move; both with --densify_until_iter 0 --start_pruning 1000000 and the clean-up guard.
#      Then TS+'s render.py (held-out views; through scripts/tsplus_render.py for the Pillow 12 fix of the Blender
#      reader, scripts/tsplus_compat.py) and metrics.py, and scripts/tsplus_mesh_eval.py.
# Env knobs: SHAPES, INPUTS ("tsdf gtref"), RUNS ("E1 E2"), ITERS (30000), OUTROOT, EVAL (1), REPORT (1).
# GPU memory: nvidia-smi sampled every second per run (whole-GPU usage, includes the CUDA context).
source slurm/common.sh
ROOT=$PWD
SHAPES=${SHAPES:-"105924 697228 77949"}
INPUTS=${INPUTS:-"tsdf gtref"}
RUNS=${RUNS:-"E1 E2"}
ITERS=${ITERS:-30000}
OUTROOT=${OUTROOT:-outputs/tsplus_routeA}
EVAL=${EVAL:-1}
REPORT=${REPORT:-1}
TS=$ROOT/.envs/tsplus
tsp() (   # run a command in the TS+ env (subshell: nothing leaks into the p2m steps)
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
echo "[job] TS+ $(git -C third_party/triangle-splatting2 rev-parse --short HEAD); shapes $SHAPES; inputs $INPUTS; runs $RUNS; iterations $ITERS"

prep_shape() {   # MeshFlow start meshes, scene folder, normals; && so the first failure stops it
  [ -f outputs/${s}_g12k4fps/align/points_aligned.ply ] || python scripts/select4k.py --from ${s}_grid12r3 --run ${s}_g12k4fps --method fps &&
  { [ -f outputs/${s}_gtsamples/align/points_aligned.ply ] || python scripts/gt_samples.py --scene $SC --run ${s}_gtsamples; } &&
  { [ -f outputs/${s}_gtk4fps/align/points_aligned.ply ] || python scripts/select4k.py --from ${s}_gtsamples --run ${s}_gtk4fps --method fps; } &&
  { [ -f outputs/${s}_g12k4fps/mesh/meshflow_s0.ply ] || python scripts/mesh_eval.py --points outputs/${s}_g12k4fps/align/points_aligned.ply \
        --scene $SC --out outputs/${s}_g12k4fps/mesh --seed 0 --dtype fp32; } &&
  { [ -f outputs/${s}_gtk4fps/mesh/meshflow_s0.ply ] || python scripts/mesh_eval.py --points outputs/${s}_gtk4fps/align/points_aligned.ply \
        --scene $SC --out outputs/${s}_gtk4fps/mesh --seed 0 --dtype fp32; } &&
  python scripts/tsplus_prep.py --scene $SC --mesh outputs/${s}_g12k4fps/mesh/meshflow_s0.ply \
      --colors outputs/${s}_grid12r3/align/points_aligned.ply --out-scene $D/scene --out-init $D/init_tsdf.npz &&
  python scripts/tsplus_prep.py --scene $SC --mesh outputs/${s}_gtk4fps/mesh/meshflow_s0.ply \
      --colors outputs/${s}_grid12r3/align/points_aligned.ply --out-scene $D/scene --out-init $D/init_gtref.npz &&
  tsp python scripts/tsplus_normals.py --scene $D/scene
}

for i in $SHAPES; do
  s=thingi_$i; SC=data/scenes_low/$s; D=$OUTROOT/$s
  mkdir -p $D
  prep_shape > $D/prep.log 2>&1 || { echo "$s prep FAILED"; tail -20 $D/prep.log; continue; }
  grep -E "^\[(mesh_eval|tsplus_prep|tsplus_normals)\]" $D/prep.log || true

  for inp in $INPUTS; do
    for E in $RUNS; do
      M=$D/${inp}_$E
      if [ -f $M/tsplus_run.json ] && [ -f $M/results.json ]; then echo "$M done already"; else
        rm -rf $M; mkdir -p $M
        FL=""; [ $E = E1 ] && FL="--lr_triangles_points_init 0"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $M/gpu_mem_mib.txt &
        SMI=$!
        t0=$(date +%s)
        if ! tsp python scripts/tsplus_from_mesh.py -s $ROOT/$D/scene -m $ROOT/$M --init_mesh $ROOT/$D/init_$inp.npz \
              --eval -w --iterations $ITERS $FL 2>&1 | tr '\r' '\n' | { grep -vE "it/s|s/it|^\s*$" || true; } > $M/train.log; then
          kill $SMI || true; echo "$M FAILED"; tail -20 $M/train.log; continue
        fi
        t1=$(date +%s)
        (cd third_party/triangle-splatting2 && tsp python $ROOT/scripts/tsplus_render.py --iteration -1 -m $ROOT/$M --skip_train --quiet \
            && tsp python metrics.py -m $ROOT/$M) > $M/render.log 2>&1 || { echo "$M render/metrics FAILED"; tail -5 $M/render.log; }
        t2=$(date +%s)
        kill $SMI || true
        echo "$((t1 - t0)) $((t2 - t1))" > $M/wall_s.txt
        { grep "\[tsplus_from_mesh\] V" $M/train.log || true; } | sed "s|^|$s $inp $E: |"
      fi
      if [ "$EVAL" = 1 ]; then
        python scripts/tsplus_mesh_eval.py --run $M --init $D/init_$inp.npz --scene $SC > $M/eval.log 2>&1 \
          && tail -1 $M/eval.log || { echo "$M eval FAILED"; tail -5 $M/eval.log; }
      fi
    done
  done
done
if [ "$REPORT" = 1 ]; then
  python scripts/tsplus_report.py --root $OUTROOT --shapes "$SHAPES" || echo "report FAILED"
fi
echo "[job] done $(date -Is)"
