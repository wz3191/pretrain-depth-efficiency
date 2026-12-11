#!/usr/bin/env bash
# Submit the GPU work as Slurm jobs. Each job runs scripts/run_all.sh for its part; jobs may start on any partition
# in config.SLURM_PARTITIONS (A100 or L4), whichever is free first, and all write to the same outputs/runs/.
#
#   bash scripts/slurm/submit.sh e1     # E1, 19 jobs: each checkpoint x {N=16,64} and x {N=256,1024}
#                                       #   (6 LR-sweep runs each) + 1 job for the E3 sweep (step0/143000, N=1024)
#   bash scripts/slurm/submit.sh e2     # E2 + E3 seeds 1-2, 9 jobs (one per checkpoint); needs the final
#                                       #   outputs/lr_table.json (git pull)
#   add --dry-run to print the sbatch commands only
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
[ $# -ge 1 ] || { echo "usage: bash scripts/slurm/submit.sh e1|e2 [--dry-run]"; exit 1; }
STAGE="$1"; shift
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
read -r PARTS CKPTS < <(python3 -c "
import sys; sys.path.insert(0, 'src'); from pde import config
print(config.SLURM_PARTITIONS, ' '.join(map(str, config.CHECKPOINTS)))")
sub() {   # sub NAME run_all-args...
  local name="$1"; shift
  local cmd=(sbatch -J "$name" -p "$PARTS" scripts/slurm/run.sbatch "$@")
  if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
}
case "$STAGE" in
  e1)
    for c in $CKPTS; do
      sub "e1_c${c}_small" --until lr --variant full --ckpt "$c" --N "16 64"
      sub "e1_c${c}_large" --until lr --variant full --ckpt "$c" --N "256 1024"
    done
    sub "e1_e3" --until lr --variant noq --ckpt "0 143000" --N "1024" ;;
  e2)
    [ -f outputs/lr_table.json ] || { echo "outputs/lr_table.json missing: git pull first"; exit 1; }
    for c in $CKPTS; do sub "e2_c${c}" --from e2 --ckpt "$c"; done ;;
  *) echo "usage: bash scripts/slurm/submit.sh e1|e2 [--dry-run]"; exit 1 ;;
esac
[ "$DRY" = 1 ] || squeue -u "$USER"
