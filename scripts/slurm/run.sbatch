#!/bin/bash
# Generic GPU job: forwards its arguments to scripts/experiments/run_grid.py.
#   sbatch -J e2_step4000 scripts/slurm/run.sbatch --exp e2 --ckpt 4000
# Submit from the repository root (the submit_*.sh helpers do this for you).
#SBATCH --account=ds_ga_1011-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
echo "job $SLURM_JOB_ID on $(hostname) args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pde_run python scripts/experiments/run_grid.py "$@"
