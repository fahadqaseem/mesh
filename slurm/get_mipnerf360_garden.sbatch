#!/bin/bash
#SBATCH --job-name=get-garden
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Mip-NeRF 360 (Barron et al. 2022) "garden" in COLMAP format -> data/mipnerf360/garden (git-ignored).
# The official zip holds all 7 scenes (~12 GB); only garden is unpacked, then the zip is deleted.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p data/mipnerf360/_dl && cd data/mipnerf360/_dl
wget -q -c http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
ls -la 360_v2.zip
unzip -q -o 360_v2.zip 'garden/*' -d ..
cd .. && rm -rf _dl
ls garden; ls garden/images_4 | wc -l; du -sh garden
