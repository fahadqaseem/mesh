#!/bin/bash
#SBATCH --job-name=p2m-garden-share
#SBATCH --partition=mdtp
# mdt25 (the VS Code node) is in mdtp: no jobs there (CLAUDE.md, Grid rules)
#SBATCH --exclude=mdt25
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Plan of 12 Dec: the garden meshes for sharing (scripts/garden_share.py): binary PLY copies of the Mesh Splatting
# (job 43683069) and TS+ (job 43616771, 6 Dec) meshes and a cropped centre version of each (same centre and radius:
# both live in the scene's COLMAP frame), in outputs/meshlab/share/.   sbatch slurm/garden_share.sbatch  (RADIUS=1.6)
source slurm/common.sh
export PYTHONPATH=$PWD/src
for m in meshsplat_garden/ms_43683069:garden_meshsplat_43683069 ts_garden/tsplus_43616771:garden_tsplus_43616771; do
  python scripts/garden_share.py --model outputs/${m%%:*} --name ${m##*:} --out outputs/meshlab/share --radius ${RADIUS:-1.6}
done
ls -la outputs/meshlab/share
echo "[job] done $(date -Is)"
