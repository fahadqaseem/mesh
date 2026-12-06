#!/bin/bash
#SBATCH --job-name=ts-garden
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Mip-NeRF 360 garden with Triangle Splatting+ or Triangle Splatting, the authors' garden settings
# (bash_scripts/m360_outdoor/eval_garden.sh in each repo; dataset path and SLURM lines replaced):
#   VARIANT=tsplus sbatch slurm/ts_garden.sbatch    # train.py -i images_4 --eval
#   VARIANT=ts     sbatch slurm/ts_garden.sbatch    # train.py -i images_4 --eval --max_shapes 5200000 --outdoor
# then render.py (test views), metrics.py, scripts/ts_stats.py. Output: outputs/ts_garden/<variant>_<jobid>/ (git-ignored).
# GPU memory: nvidia-smi sampled every second (whole-GPU usage, so it includes the CUDA context).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VARIANT=${VARIANT:?set VARIANT=tsplus or VARIANT=ts}
case $VARIANT in
  tsplus) REPO=third_party/triangle-splatting2; FLAGS="" ;;
  ts)     REPO=third_party/triangle-splatting;  FLAGS="--max_shapes 5200000 --outdoor" ;;
esac
ROOT=$PWD; ENV=$ROOT/.envs/$VARIANT
export PATH=$ENV/bin:/wsu/el7/cuda/12.4/bin:$PATH
export LD_LIBRARY_PATH=$ENV/lib:/wsu/el7/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$ROOT/.envs/$VARIANT-build/pkg${PYTHONPATH:+:$PYTHONPATH}   # TS+ Delaunay module (triangulation)
export TORCH_HOME=$ROOT/ckpt/torch_home PYTHONUNBUFFERED=1                    # LPIPS VGG weights land here
SCENE=$ROOT/data/mipnerf360/garden
OUT=$ROOT/outputs/ts_garden/${VARIANT}_$SLURM_JOB_ID
mkdir -p $OUT
echo "[job] $VARIANT $SLURM_JOB_ID on $(hostname) $(date -Is); repo $(git -C $REPO rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, diff_triangle_rasterization, simple_knn._C; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
[ $VARIANT = tsplus ] && python -c "import triangulation, pytorch3d; print('triangulation + pytorch3d ok')"

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $OUT/gpu_mem_mib.txt &
SMI=$!
cd $REPO
t0=$(date +%s)
python train.py -s $SCENE -i images_4 -m $OUT --eval --quiet $FLAGS 2>&1 | tee $OUT/train.log | grep -vE "^\s*$|it/s\]" | tail -40
t1=$(date +%s)
python render.py --iteration 30000 -s $SCENE -m $OUT --eval --skip_train --quiet
t2=$(date +%s)
kill $SMI || true
python metrics.py -m $OUT
cd $ROOT
python scripts/ts_stats.py --variant $VARIANT --model $OUT --train-s $((t1 - t0)) --render-s $((t2 - t1)) \
    --gpu-mem $OUT/gpu_mem_mib.txt --job $SLURM_JOB_ID
echo "[job] done $(date -Is)"
