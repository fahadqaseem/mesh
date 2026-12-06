#!/bin/bash
#SBATCH --job-name=p2m-check-gpu
#SBATCH --partition=galhp
#SBATCH --qos=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Smoke test of the pipeline env on one L40S: torch sees the GPU, VGGT-1B from ckpt/vggt on 8 of VGGT's own example
# photos (kitchen), MeshFlow from ckpt/meshflow on a synthetic sphere. Writes outputs/_check_gpu/ (git-ignored).
source slurm/common.sh
python scripts/check_gpu.py --out outputs/_check_gpu
