#!/bin/bash
#SBATCH --job-name=p2m-routeA2
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Route A again (10 Dec plan, step 2): TS+ from a MeshFlow mesh, topology fixed, on the rig chosen in step 1, both
# starts, on 3 set B shapes plus thingi_105924 re-rendered with hard-edged colour patches ("105924p").
# Train views: the rig's views (the pipeline's input); test views: the 8 held-out views of data/scenes_heldout (no run
# trains on them). Variants (scripts/tsplus_from_mesh.py), each on top of the one before it up to E2bgslow:
#   E1        frozen vertices (as before)                 E2        vertices move (as before)
#   E1bg      E1 + random background: the frozen baseline of the random-background variants (smoke test 43643607:
#             the background alone gave +3.3 dB held-out PSNR at 500 iterations with the vertices frozen)
#   E2bg      + random background colour every iteration (GT composited with the render alpha)
#   E2bgslow  + vertex lr x0.1 (TS+ 0.0015 -> 0.00015) and vertices frozen until iteration 5000 (colours settle)
#   a05, a5   E2bgslow + (a) Laplacian on the displacement V - V0, kappa 0.05 (strong) and 0.5 (weak)
#   b         E2bgslow + (b) normal-only motion (V = V0 + t n0, Adam on the scalar t)
#   c05, c5   E2bgslow + (c) umbrella Laplacian on V, kappa 0.05 and 0.5
#   ls3e2, ls3e3  random background, frozen until 5000, Large Steps (lambda 19, AdamUniform lr 3e-2 (paper) and 3e-3)
#   e5, e05   (11 Dec, item 3) E2bg + (e) Laplacian of the normal part of V - V0 (kappa 0.5, 0.05) + fold guard 0.1
#   e5slow    E2bgslow + the same (e) at kappa 0.5;  e5g60: e5 with the guard from 60 degrees;  e5nf: e5 without it
#   E2bgfg    E2bg + fold guard only
#   e5nfF     (11 Dec, second part, item B) e5nf + edge flips every 500 iterations (V fixed); e5nfFt: + in-surface
#             smoothing kappa_t 0.5 (scripts/tsplus_from_mesh.py --flip_every, --tangent_smooth); e5nfF100: flips every 100
# MODE=prep   one array task per shape token: (patch shape) the pipeline on the patch photos, MeshFlow start meshes,
#             scene folders (tsplus_prep.py), Metric3D normals of the train views
# MODE=run    one array task per (shape, start, variant): train, TS+ render.py + metrics.py on the held-out views,
#             scripts/tsplus_mesh_eval.py (colour-boundary test for the patch shape)
# MODE=report (CPU is enough) scripts/routeA2_report.py
# Submit: slurm/routeA2_submit.sh (prep -> run array -> report, with dependencies).
# CAMS=vggt (11 Dec plan, item 2; give it its own OUTROOT): training cameras = the pipeline's VGGT cameras mapped into
# the GT frame by its align/sim3.json (camera variant B, scripts/tsplus_prep.py --cameras vggt); held-out views keep GT.
# NORMALS_FROM=<another OUTROOT> copies that root's Metric3D normal maps of the same shape (same training images) instead
# of running Metric3D: the prep then needs no GPU.
source slurm/common.sh
ROOT=$PWD
RIG=${RIG:?set RIG to the rig chosen in step 1 (v8, v12, v24 or v30)}
TOKENS=(${TOKENS:-105924 697228 77949 105924p})
INPUTS=(tsdf gtref)
VARIANTS=(${VARIANTS:-E1 E1bg E2 E2bg E2bgslow a05 a5 b c05 c5 ls3e2 ls3e3})
ITERS=${ITERS:-30000}
OUTROOT=${OUTROOT:-outputs/routeA2}
TS=$ROOT/.envs/tsplus
tsp() (   # run a command in the TS+ env (subshell: nothing leaks into the p2m steps)
  export PATH=$TS/bin:/wsu/el7/cuda/12.4/bin:$PATH
  export LD_LIBRARY_PATH=$TS/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
  export PYTHONPATH=$ROOT/.envs/tsplus-build/pkg TORCH_HOME=$ROOT/ckpt/torch_home
  "$@"
)
case $RIG in
  v8)  SCROOT=data/scenes_r24; IDS="0,2,4,6,9,11,13,15" ;;
  v12) SCROOT=data/scenes_r24; IDS="0,2,4,6,9,11,13,15,17,19,21,23" ;;
  v24) SCROOT=data/scenes_r24; IDS=all ;;
  v30) SCROOT=data/scenes_r30; IDS=all ;;
esac

P=${PTS:-$RIG}   # points run suffix: the rig (default), or e.g. PTS=v24m2 (11 Dec: the v24 rig with TSDF min_views 2)
shape_vars() {   # $1 = token -> s, SC, HELD, IMG, TEX, RUNP (pipeline run), D (Route A folder)
  local i=$1
  if [[ $i == *+proc ]]; then          # step 3 control: the same ShapeNet object, procedural texture (images_proc)
    s=${i%+proc}; SC=$SCROOT/$s; HELD=data/scenes_heldout/$s; IMG=images_proc; TEX=procedural; RUNP=${s}_proc_$P
    D=$OUTROOT/${s}_proc
    return
  fi
  if [[ $i == *_* ]]; then             # a scene name (step 3: shapenet_<synset>_<id>, own materials)
    s=$i; SC=$SCROOT/$s; HELD=data/scenes_heldout/$s; IMG=images_tex; TEX=original; RUNP=${s}_$P; D=$OUTROOT/$s
    return
  fi
  s=thingi_${i%p}; SC=$SCROOT/$s; HELD=data/scenes_heldout/$s
  if [ "${i: -1}" = p ]; then IMG=images_patch; TEX=patches; RUNP=${s}_patch_$P; D=$OUTROOT/${s}_patch
  else IMG=images_tex; TEX=procedural; RUNP=${s}_$P; D=$OUTROOT/$s; fi
}

CAMFL=""
case ${MODE:?set MODE=prep, run or report} in
prep)
  shape_vars ${TOKENS[$SLURM_ARRAY_TASK_ID]}
  [ "${CAMS:-gt}" = vggt ] && CAMFL="--cameras vggt --run outputs/$RUNP"
  mkdir -p $D
  echo "[prep] $s $TEX rig $RIG -> $D"
  {
    if [ ! -f outputs/$RUNP/eval/signed_offset.json ]; then              # (patch shape) the pipeline on its photos
      mkdir -p outputs/$RUNP
      python scripts/run_points.py --images $SC/$IMG --run $RUNP --view-ids $IDS > outputs/$RUNP/run.log 2>&1 &&
      python scripts/align.py --run $RUNP --scene $SC && python scripts/points_eval.py --run $RUNP --scene $SC &&
      python -c "import sys; sys.path.insert(0, 'scripts'); from ds_report import score_new; \
r = score_new('$s', '${RUNP#$s}'); print('[score] $RUNP CD %.3f out@0.02 %.1f' % (r['CD'], r['out@0.02']))"
    fi &&
    { [ -f outputs/${RUNP}k4fps/mesh/meshflow_s0.ply ] || {
        python scripts/select4k.py --from $RUNP --run ${RUNP}k4fps --method fps &&
        python scripts/mesh_eval.py --points outputs/${RUNP}k4fps/align/points_aligned.ply --scene $SC \
            --out outputs/${RUNP}k4fps/mesh --seed 0 --dtype fp32; }; } &&
    { [ -f outputs/${s}_gtk4fps/mesh/meshflow_s0.ply ] || {
        { [ -f outputs/${s}_gtsamples/align/points_aligned.ply ] || python scripts/gt_samples.py --scene $SC --run ${s}_gtsamples; } &&
        { [ -f outputs/${s}_gtk4fps/align/points_aligned.ply ] || python scripts/select4k.py --from ${s}_gtsamples --run ${s}_gtk4fps --method fps; } &&
        python scripts/mesh_eval.py --points outputs/${s}_gtk4fps/align/points_aligned.ply --scene $SC \
            --out outputs/${s}_gtk4fps/mesh --seed 0 --dtype fp32; }; } &&
    python scripts/tsplus_prep.py --scene $SC --mesh outputs/${RUNP}k4fps/mesh/meshflow_s0.ply \
        --colors outputs/$RUNP/align/points_aligned.ply --out-scene $D/scene --out-init $D/init_tsdf.npz \
        --train-ids $IDS --test-scene $HELD --images $IMG $CAMFL &&
    python scripts/tsplus_prep.py --scene $SC --mesh outputs/${s}_gtk4fps/mesh/meshflow_s0.ply \
        --colors outputs/$RUNP/align/points_aligned.ply --out-scene $D/scene --out-init $D/init_gtref.npz \
        --train-ids $IDS --test-scene $HELD --images $IMG $CAMFL &&
    if [ -n "${NORMALS_FROM:-}" ] && [ -d $NORMALS_FROM/$(basename $D)/scene/normals ]; then   # same train images
      mkdir -p $D/scene/normals && cp -n $NORMALS_FROM/$(basename $D)/scene/normals/*.png $D/scene/normals/ &&
      echo "[tsplus_normals] copied $(ls $D/scene/normals | wc -l) normal maps from $NORMALS_FROM/$(basename $D)/scene/normals"
    else tsp python scripts/tsplus_normals.py --scene $D/scene; fi
  } > $D/prep.log 2>&1 || { echo "$D prep FAILED"; tail -20 $D/prep.log; exit 1; }
  grep -E "^\[(score|mesh_eval|tsplus_prep|tsplus_normals)\]" $D/prep.log || true
  ;;
run)
  t=$SLURM_ARRAY_TASK_ID; nv=${#VARIANTS[@]}
  E=${VARIANTS[$((t % nv))]}; t=$((t / nv)); inp=${INPUTS[$((t % 2))]}; shape_vars ${TOKENS[$((t / 2))]}
  SLOW="--random_background --lr_triangles_points_init 0.00015 --vertex_freeze_until 5000"
  case $E in
    E1) FL="--lr_triangles_points_init 0" ;;
    E1bg) FL="--lr_triangles_points_init 0 --random_background" ;;
    E2) FL="" ;;
    E2bg) FL="--random_background" ;;
    E2bgslow) FL="$SLOW" ;;
    a05) FL="$SLOW --smooth disp_lap --smooth_kappa 0.05" ;;
    a5) FL="$SLOW --smooth disp_lap --smooth_kappa 0.5" ;;
    b) FL="$SLOW --smooth normal_only" ;;
    c05) FL="$SLOW --smooth umbrella --smooth_kappa 0.05" ;;
    c5) FL="$SLOW --smooth umbrella --smooth_kappa 0.5" ;;
    ls3e2) FL="--random_background --vertex_freeze_until 5000 --smooth largesteps --ls_lr 3e-2" ;;
    ls3e3) FL="--random_background --vertex_freeze_until 5000 --smooth largesteps --ls_lr 3e-3" ;;
    # 11 Dec plan, item 3: (e) normal-part Laplacian + fold guard, on E2bg unless marked slow
    e5) FL="--random_background --smooth normal_lap --smooth_kappa 0.5 --fold_guard 0.1" ;;
    e05) FL="--random_background --smooth normal_lap --smooth_kappa 0.05 --fold_guard 0.1" ;;
    e5slow) FL="$SLOW --smooth normal_lap --smooth_kappa 0.5 --fold_guard 0.1" ;;
    e5g60) FL="--random_background --smooth normal_lap --smooth_kappa 0.5 --fold_guard 0.1 --fold_cos 0.5" ;;
    e5nf) FL="--random_background --smooth normal_lap --smooth_kappa 0.5" ;;
    # 11 Dec, second part, item B: e5nf + edge flips every 500 iterations (V fixed, faces updated); + weak in-surface
    # smoothing (tangential umbrella Laplacian, kappa_t 0.5) against slivers
    e5nfF) FL="--random_background --smooth normal_lap --smooth_kappa 0.5 --flip_every 500" ;;
    e5nfFt) FL="--random_background --smooth normal_lap --smooth_kappa 0.5 --flip_every 500 --tangent_smooth 0.5" ;;
    # flips every 100 iterations: in the smoke test (43654893) folds grew from 18 to 815 edges in the first 500
    # iterations of vertex motion, faster than a pass every 500 removes them
    e5nfF100) FL="--random_background --smooth normal_lap --smooth_kappa 0.5 --flip_every 100" ;;
    E2bgfg) FL="--random_background --fold_guard 0.1" ;;
    *) echo "unknown variant $E"; exit 1 ;;
  esac
  M=$D/${inp}_$E
  echo "[run] $s $TEX $inp $E ($FL) -> $M"
  if [ -f $M/tsplus_run.json ] && [ -f $M/results.json ]; then echo "$M done already"; else
    rm -rf $M; mkdir -p $M
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $M/gpu_mem_mib.txt &
    SMI=$!
    t0=$(date +%s)
    if ! tsp python scripts/tsplus_from_mesh.py -s $ROOT/$D/scene -m $ROOT/$M --init_mesh $ROOT/$D/init_$inp.npz \
          --eval -w --iterations $ITERS $FL 2>&1 | tr '\r' '\n' | { grep -vE "it/s|s/it|^\s*$" || true; } > $M/train.log; then
      kill $SMI || true; echo "$M FAILED"; tail -20 $M/train.log; exit 1
    fi
    t1=$(date +%s)
    (cd third_party/triangle-splatting2 && tsp python $ROOT/scripts/tsplus_render.py --iteration -1 -m $ROOT/$M --skip_train --quiet \
        && tsp python metrics.py -m $ROOT/$M) > $M/render.log 2>&1 || { echo "$M render/metrics FAILED"; tail -5 $M/render.log; }
    t2=$(date +%s)
    kill $SMI || true
    echo "$((t1 - t0)) $((t2 - t1))" > $M/wall_s.txt
    { grep "\[tsplus_from_mesh\]" $M/train.log || true; }
  fi
  python scripts/tsplus_mesh_eval.py --run $M --init $D/init_$inp.npz --scene $SC --texture $TEX > $M/eval.log 2>&1 \
    && tail -1 $M/eval.log || { echo "$M eval FAILED"; tail -5 $M/eval.log; exit 1; }
  ;;
report)
  for t in "${TOKENS[@]}"; do      # in-surface colour-boundary test: patch runs and their procedural control
    if [ "${t: -1}" = p ] && [[ $t != *_* ]]; then
      python scripts/colour_boundary_check.py --runs $OUTROOT/thingi_${t%p}_patch/*_* $OUTROOT/thingi_${t%p}/*_* \
        || echo "[report] colour_boundary_check failed; the patch table will lack the in-surface numbers"
    fi
    if [[ $t == shapenet_* ]] && [[ $t != *+proc ]]; then   # step 3: the GT's material colours; control <t>_proc
      python scripts/colour_boundary_check.py --runs $OUTROOT/$t/*_* $(ls -d $OUTROOT/${t}_proc/*_* 2>/dev/null) \
        || echo "[report] colour_boundary_check failed for $t"
    fi
  done
  python scripts/routeA2_report.py --root $OUTROOT --rig $RIG --tokens "${TOKENS[*]}" --variants "${VARIANTS[*]}" \
    ${REPORT_ARGS:-} ${REPORT_TITLE:+--title "$REPORT_TITLE"}   # step 3 (slurm/step3_submit.sh): own name, date, --best
  ;;
esac
echo "[job] done $(date -Is)"
