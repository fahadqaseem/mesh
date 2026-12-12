#!/bin/bash
#SBATCH --job-name=ms-garden
#SBATCH --partition=galhp,gmsap
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Mesh Splatting (third_party/mesh-splatting at 2a810a6, Held et al., CVPR 2026) on Mip-NeRF 360 garden with the
# authors' settings (env: slurm/meshsplat_setup.sbatch):
#  1. priors, once per scene folder (the paper uses Metric3D normals with the 2DGS normal term in all experiments except
#     DTU, and Depth Anything v2 depth with beta_d 0.01 outdoors: Sec. 3.5, Table 5):
#     - extract_normals.py -s <scene> -i images_4 (README "Normal supervision"; Metric3D ViT-small in fp16) -> normals_4/
#     - Depth Anything v2 Large: run.py --encoder vitl --pred-only --grayscale on images_4 (README "Depth supervision";
#       the loss compares the map with the render pixel by pixel, so it must be at the training resolution), then
#       utils/make_depth_scale.py -> depth/ and sparse/0/depth_params.json
#  2. train.py -i images_4 --quiet --eval --test_iterations -1 (full_eval.py's command for the outdoor scenes;
#     bash_scripts/m360_outdoor/eval_garden.sh passes --max_shapes and --outdoor, which this train.py does not accept)
#  3. render.py --iteration 30000 --eval --skip_train --quiet (4x supersampling, set in render.py), metrics.py
#  4. scripts/ts_stats.py (PSNR, time, GPU memory, counts, renders strip) and scripts/mesh_export.py (OBJ for MeshLab
#     under outputs/meshlab/, edge-length and aspect-ratio statistics)
# Scene: data/mipnerf360_ms/garden: images_4 and the COLMAP model linked from data/mipnerf360/garden, with its own
# normals, depth and depth_params.json (the TS+ run's normals_4 in data/mipnerf360/garden came from Metric3D ViT-large
# and are not used). GPU memory: nvidia-smi every second (whole GPU, includes the CUDA context), as for TS+.
# Before the priors, scripts/rdel_smoke.py runs the restricted Delaunay step on an icosphere (it runs once, at
# iteration 11,000, and the env uses taichi 1.7.1 for gstaichi): a failure stops the job in seconds.
#   sbatch slurm/meshsplat_garden.sbatch            -> outputs/meshsplat_garden/ms_<jobid>/ (git-ignored)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$PWD; REPO=$ROOT/third_party/mesh-splatting; ENV=$ROOT/.envs/meshsplat
export PATH=$ENV/bin:$PATH
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export TORCH_HOME=$ROOT/ckpt/torch_home HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Without TI_MANYLINUX2014_OK, taichi 1.7.1 (our stand-in for gstaichi) checks the pip version on import
# (taichi/_lib/utils.py:203-245, 'import pip'); setuptools' distutils hack then stops redirecting distutils
# (_distutils_hack spec_for_pip, Python < 3.12), and train.py's later 'import setuptools' (torchvision -> torch._dynamo
# -> triton) fails on an assertion (job 43683042). The variable skips the check and its glibc warning.
export TI_MANYLINUX2014_OK=1
export PYTHONPATH=$ROOT/.envs/meshsplat-build/submodules/effrdel/src${PYTHONPATH:+:$PYTHONPATH}  # effrdel's top-level modules
SCENE=$ROOT/data/mipnerf360_ms/garden
OUT=$ROOT/outputs/meshsplat_garden/ms_$SLURM_JOB_ID
mkdir -p $OUT
echo "[job] meshsplat garden $SLURM_JOB_ID on $(hostname) $(date -Is); repo $(git -C $REPO rev-parse --short HEAD); git $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, rdel, diff_triangle_rasterization, simple_knn._C, gstaichi; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
python scripts/rdel_smoke.py          # the restricted Delaunay step (taichi 1.7.1 for gstaichi) works on this GPU

tp0=$(date +%s)
if [ ! -f $SCENE/normals_4/DSC07956.png ]; then (cd $REPO && python extract_normals.py -s $SCENE -i images_4 2>&1 | grep -v "it/s\]" | tail -5); fi
tp1=$(date +%s)
if [ ! -f $SCENE/depth/DSC07956.png ]; then
  # run.py loads checkpoints/depth_anything_v2_vitl.pth from the working folder: ckpt/depth_anything_v2 holds it
  (cd $ROOT/ckpt/depth_anything_v2 && python $ROOT/third_party/Depth-Anything-V2/run.py --encoder vitl --pred-only \
      --grayscale --img-path $SCENE/images_4 --outdir $SCENE/depth | tail -2)
fi
if [ ! -f $SCENE/sparse/0/depth_params.json ]; then (cd $REPO && python utils/make_depth_scale.py --base_dir $SCENE --depths_dir $SCENE/depth); fi
tp2=$(date +%s)
echo "[job] priors: normals $((tp1 - tp0)) s, depth $((tp2 - tp1)) s ($(ls $SCENE/normals_4 | wc -l) normal maps, $(ls $SCENE/depth | wc -l) depth maps)"

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $OUT/gpu_mem_mib.txt &
SMI=$!
cd $REPO
t0=$(date +%s)
python train.py -s $SCENE -i images_4 -m $OUT --quiet --eval --test_iterations -1 2>&1 | tee $OUT/train.log | grep -vE "^\s*$|it/s\]" | tail -40
t1=$(date +%s)
python render.py --iteration 30000 -s $SCENE -m $OUT --eval --skip_train --quiet
t2=$(date +%s)
kill $SMI || true
python metrics.py -m $OUT
cd $ROOT
python scripts/ts_stats.py --variant meshsplat --model $OUT --train-s $((t1 - t0)) --render-s $((t2 - t1)) \
    --gpu-mem $OUT/gpu_mem_mib.txt --job $SLURM_JOB_ID
PYTHONPATH=$ROOT/src python scripts/mesh_export.py --state $OUT/point_cloud/iteration_30000/point_cloud_state_dict.pt \
    --cameras $OUT/cameras.json --train-width 1297 --out $ROOT/outputs/meshlab/garden_meshsplat_$SLURM_JOB_ID.obj \
    --json $OUT/mesh_stats.json
echo "[job] done $(date -Is)"
