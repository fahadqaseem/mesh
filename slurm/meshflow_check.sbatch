#!/bin/bash
#SBATCH --job-name=meshflow-check
#SBATCH --partition=galhp,gmsap
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Task 3 of the plan after the meeting of 11 Dec: MeshFlow with its default input.
#  A. MeshFlow's own inference script (third_party/meshflow/inference_dit.py, its defaults: seed 42, bf16, steps from the
#     config, no reference image, no torch.compile) on 3 examples of its demo gallery (Hugging Face Space
#     facebook/meshflow at 6598f8d, assets/gallery/surface_pc: 4,096-point surface clouds; chair 3420114342, goblet
#     0915630304, deer 4533664683) -> outputs/meshflow_examples/dit/
#  B. Our start meshes rebuilt with MeshFlow's default random pick: scripts/mesh_eval.py on the dense cloud each FPS start
#     was picked from (MeshFlow resamples 4,096 points with torch.randperm, seeded by --seed), seed 0 and fp32 as the FPS
#     starts, scored with protocol v1 against the same GT scene -> outputs/<source run>/mesh/meshflow_s0.{ply,json}
#     Starts: every Route A start (<run>k4fps of the Thingi and ShapeNet shapes) and the v24m2 MeshFlow column of set B.
#  C. Every mesh of A and B (and the FPS starts, for side by side) as OBJ under outputs/meshlab/ (scripts/mesh_export.py).
#   sbatch slurm/meshflow_check.sbatch       (finished steps are skipped on a rerun)
source slurm/common.sh
ROOT=$PWD
export PYTHONPATH=$ROOT/src
EX=data/meshflow_examples/surface_pc
OUTA=outputs/meshflow_examples/dit
if [ ! -f $OUTA/generated_meshes/4533664683.glb ]; then
  (cd third_party/meshflow && python inference_dit.py --model_path $ROOT/ckpt/meshflow/meshflow --input $ROOT/$EX \
      --output $ROOT/$OUTA) 2>&1 | grep -vE "it/s\]|^\s*$" | tail -20
fi
mkdir -p outputs/meshlab/meshflow_examples outputs/meshlab/start_meshes
for g in $OUTA/generated_meshes/*.glb; do          # full output to a file: '| head -1' broke the pipe (job 43681864)
  n=$(basename ${g%.glb})
  python scripts/mesh_export.py --mesh $g --out outputs/meshlab/meshflow_examples/$n.obj > $OUTA/${n}_export.txt
  head -1 $OUTA/${n}_export.txt
done

SETB="103356 105924 1146183 290506 40550 593381 59706 697228 73155 77949 84620 94668"
STARTS=$(cd outputs && ls -d shapenet_*k4fps thingi_{105924,697228,77949}_{gt,g12,v24,v24m2}k4fps thingi_105924_patch_{v24,v24m2}k4fps 2>/dev/null)
for s in $SETB; do STARTS="$STARTS thingi_${s}_v24m2k4fps"; done
for b in $(echo $STARTS | tr ' ' '\n' | sort -u); do
  [ -f outputs/$b/mesh/meshflow_s0.json ] || continue
  src=${b%k4fps}
  case $src in *_gt) src=${src%_gt}_gtsamples ;; *_g12) src=${src%_g12}_grid12r3 ;; esac
  sc=$(python -c "import json; print(json.load(open('outputs/$b/mesh/meshflow_s0.json'))['scene'])")
  if [ ! -f outputs/$src/mesh/meshflow_s0.json ]; then
    python scripts/mesh_eval.py --points outputs/$src/align/points_aligned.ply --scene $sc --out outputs/$src/mesh \
        --seed 0 --dtype fp32 2>&1 | grep -E "^\[mesh_eval\]|Error|error" | tail -3 || echo "[start] $src: mesh_eval failed"
  fi
  [ -f outputs/$src/mesh/meshflow_s0.json ] || continue   # one failed start does not stop the others
  for m in $b $src; do
    [ -f outputs/meshlab/start_meshes/${m}_meshflow_s0.obj ] || \
      python scripts/mesh_export.py --mesh outputs/$m/mesh/meshflow_s0.ply --out outputs/meshlab/start_meshes/${m}_meshflow_s0.obj \
          > /dev/null || echo "[export] failed: $m"
  done
  python -c "
import json; a=json.load(open('outputs/$b/mesh/meshflow_s0.json')); r=json.load(open('outputs/$src/mesh/meshflow_s0.json'))
print(f'[start] $src  FPS V {a[\"V\"]:5d} CD {a[\"CD\"]:7.3f}   default V {r[\"V\"]:5d} CD {r[\"CD\"]:7.3f}')"
done
echo "[job] done $(date -Is)"
