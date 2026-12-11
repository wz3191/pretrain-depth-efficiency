#!/usr/bin/env bash
# Batch alternative to scripts/run_all.sh (the interactive workflow in the README is the one we use).
# Submits one Slurm job per part of config.PARTS; each job runs run_all.sh for its checkpoints.
#   bash scripts/slurm/submit.sh 2      # 2 jobs (2 GPUs)
#   bash scripts/slurm/submit.sh 3      # 3 jobs (3 GPUs)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
M="${1:?usage: bash scripts/slurm/submit.sh {2|3}}"
for i in $(seq 1 "$M"); do
  ck=$(python3 -c "import sys; sys.path.insert(0,'src'); from pde import config; print(*config.PARTS[$M][$i])")
  sbatch -J "pde_part$i" scripts/slurm/run.sbatch --ckpt "$ck"
done
squeue -u "$USER"
