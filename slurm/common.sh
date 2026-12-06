# Sourced by every photo2mesh job on the Wayne State Grid. Own env, own caches: nothing shared with other projects.
# No `module load cuda`: the torch 2.6.0+cu124 wheel ships its own CUDA runtime (driver 580 supports it).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export P2M_ENV="$SLURM_SUBMIT_DIR/.envs/p2m"
export PATH="$P2M_ENV/bin:$PATH"
export HF_HOME="$SLURM_SUBMIT_DIR/ckpt/hf_home"          # checkpoints are local in ckpt/; this only catches strays
export HF_HUB_OFFLINE=1                                   # never download inside a job
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p logs
echo "[job] $SLURM_JOB_NAME $SLURM_JOB_ID on $(hostname) at $(date -Is); git $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
