#!/bin/bash
#SBATCH --job-name=p2m-cd-spread
#SBATCH --partition=mdtp
#SBATCH --qos=primary
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: Chamfer spread over the 5k cloud pick, Grid vs Mac (scripts/cd_subsample_spread.py).
source slurm/common.sh
python scripts/cd_subsample_spread.py
