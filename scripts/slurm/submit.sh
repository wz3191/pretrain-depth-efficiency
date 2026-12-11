#!/usr/bin/env bash
# Submit one stage of the experiment plan as several parallel GPU jobs. Run from the repository root.
#   bash scripts/slurm/submit.sh pilot   # 1 job : 2 runs
#   bash scripts/slurm/submit.sh e1a     # 3 jobs: 36 runs   -> then: python scripts/experiments/select_lr.py
#   bash scripts/slurm/submit.sh e1b     # 4 jobs: 48 runs + 1 job for E3 (6 runs)
#                                        #          -> then: python scripts/experiments/select_lr.py
#   bash scripts/slurm/submit.sh e2      # 15 jobs: one per checkpoint, 12 runs each
# Extra arguments are passed on, e.g.  bash scripts/slurm/submit.sh e2 --reduced
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
stage="$1"; shift || true
S=scripts/slurm/run.sbatch
case "$stage" in
  pilot) sbatch -J pilot --time=01:00:00 "$S" --exp pilot "$@" ;;
  e1a)   for i in 1 2 3; do sbatch -J "e1a_$i" "$S" --exp e1a --shard "$i" --num-shards 3 "$@"; done ;;
  e1b)   for i in 1 2 3 4; do sbatch -J "e1b_$i" "$S" --exp e1b --shard "$i" --num-shards 4 "$@"; done
         sbatch -J e3 --time=01:30:00 "$S" --exp e3 "$@" ;;
  e3)    sbatch -J e3 --time=01:30:00 "$S" --exp e3 "$@" ;;
  e2)    for c in $(python3 -c "import sys; sys.path.insert(0,'src'); from pde import config; print(*config.CHECKPOINTS)"); do
           sbatch -J "e2_step$c" "$S" --exp e2 --ckpt "$c" "$@"
         done ;;
  *) echo "usage: bash scripts/slurm/submit.sh {pilot|e1a|e1b|e3|e2} [extra run_grid args]"; exit 1 ;;
esac
squeue -u "$USER"
