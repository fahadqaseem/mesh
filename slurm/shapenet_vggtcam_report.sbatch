#!/bin/bash
#SBATCH --job-name=p2m-sn-vggtcam-report
#SBATCH --partition=galhp,gmsap
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# 11 Dec, step 3 follow-up: do ShapeNet's GT-start gains (a5, c5: x0.96 after ICP with GT cameras) survive the
# pipeline's VGGT cameras? Sim(3) ICP Chamfer of the VGGT-camera runs (outputs/routeA_shapenet_vggtcam, queue
# 43653903), then scripts/camera_check_report.py on the GT starts of the 3 objects whose VGGT cameras fit.
# CPU work; it asks for a GPU only because the GPU partitions free up for us long before mdtp does.
cd ~/mesh
mkdir -p logs
export SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$HOME/mesh}
source slurm/common.sh
SH="shapenet_03467517_e0d1720034ed6333 shapenet_03642806_3e9af28eb2d6e216 shapenet_02828884_1bace34d2c1dc49b"
RUNS=$(for s in $SH; do for v in E1bg a5 c5; do d=outputs/routeA_shapenet_vggtcam/$s/gtref_$v; [ -f $d/eval.json ] && echo -n "$d "; done; done)
echo "[job] $SLURM_JOB_NAME ${SLURM_JOB_ID:-} on $(hostname) at $(date -Is); $(echo $RUNS | wc -w) VGGT-camera runs"
python scripts/icp_chamfer.py --runs $RUNS --out outputs/icp_chamfer_shapenet_vggtcam.json
python scripts/camera_check_report.py --shapes $SH --start gtref --gt-root outputs/routeA_shapenet \
    --vggt-root outputs/routeA_shapenet_vggtcam \
    --icp outputs/icp_chamfer_shapenet_gtref.json outputs/icp_chamfer_shapenet_vggtcam.json \
    --json outputs/camera_check_shapenet_gtref.json --out docs/results/2026-12-11_camera_check_shapenet_gtref.md
echo "[job] done $(date -Is)"
