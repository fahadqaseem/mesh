#!/bin/bash
#SBATCH --job-name=mesh-export
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# OBJ for MeshLab + statistics of a saved mesh (scripts/mesh_export.py), in the pipeline env:
#   ARGS="--state <model>/point_cloud/iteration_30000/point_cloud_state_dict.pt --cameras <model>/cameras.json \
#         --train-width <training image width> --out outputs/meshlab/<name>.obj --json <model>/mesh_stats.json" \
#   sbatch slurm/mesh_export.sbatch
# (--train-width: cameras.json stores the COLMAP image width and focal; the pixel statistics need the training width,
#  e.g. 1297 for Mip-NeRF 360 images_4)
source slurm/common.sh
export PYTHONPATH=$SLURM_SUBMIT_DIR/src
/usr/bin/time -v python scripts/mesh_export.py ${ARGS:?set ARGS} 2> >(grep -E "Maximum resident|Elapsed|Exit status" >&2)
echo "[job] done $(date -Is)"
