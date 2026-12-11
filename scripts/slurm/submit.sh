#!/usr/bin/env bash
# Submit one Slurm job per (checkpoint, N) cell: 9 x 4 = 36 jobs. Each job runs scripts/run_all.sh for its cell:
# LR sweep (+ extra LRs at the edge) -> seeds 1 and 2 at the chosen LR (+ E3 in the two N=1024 cells of step0 and
# step143000). Jobs may start on any partition in config.SLURM_PARTITIONS (A100 or L4), whichever is free first.
#   bash scripts/slurm/submit.sh               # everything (E1 + E2 + E3)
#   bash scripts/slurm/submit.sh --until lr    # E1 only
#   bash scripts/slurm/submit.sh --dry-run     # print the sbatch commands only
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
ARGS=(); DRY=0
for a in "$@"; do [ "$a" = --dry-run ] && DRY=1 || ARGS+=("$a"); done
read -r PARTS CKPTS NS < <(python3 -c "
import sys; sys.path.insert(0, 'src'); from pde import config
print(config.SLURM_PARTITIONS, ','.join(map(str, config.CHECKPOINTS)), ','.join(map(str, config.N_VALUES)))")
for c in ${CKPTS//,/ }; do
  for n in ${NS//,/ }; do
    cmd=(sbatch -J "c${c}_N${n}" -p "$PARTS" scripts/slurm/run.sbatch --ckpt "$c" --N "$n" "${ARGS[@]}")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done
done
[ "$DRY" = 1 ] || squeue -u "$USER"
