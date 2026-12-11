#!/usr/bin/env bash
# Run every GPU stage back to back inside ONE interactive GPU session, so the GPU is never idle between stages
# (Cloud Bursting shuts down instances whose GPU stays idle for ~20 minutes). Steps:
#   1. E1  LR sweep: every (checkpoint, N) x {1e-5, 3e-5, 1e-4}, seed 0
#   2. select_lr.py: each cell takes its best LR on dev; a cell whose best LR is at the edge of what was tried
#      gets the next LR on the ladder, and steps 1-2 repeat until every cell is final
#   3. E2  seeds 1 and 2 at each cell's LR (seed 0 is the E1 run) + E3 (question removed) alongside
#
#   bash scripts/run_all.sh                                    # everything, all 9 checkpoints, on this GPU
#   bash scripts/run_all.sh --ckpt "0 4000 143000"             # only these checkpoints (one part of config.PARTS;
#                                                              #   other machines run the other parts)
#   bash scripts/run_all.sh --until lr                         # E1 only: stop after the learning rates are final
#   bash scripts/run_all.sh --from e2                          # E2 + E3 only (needs the final outputs/lr_table.json)
#   bash scripts/run_all.sh --workers 2                        # processes per GPU (default 3)
#   bash scripts/run_all.sh --reduced                          # emergency plan (6 checkpoints)
#   bash scripts/run_all.sh --dry-run                          # list what would run
#
# Safe to re-run at any time: finished runs are skipped. Start it with nohup so it survives a closed browser tab:
#   nohup bash scripts/run_all.sh --ckpt "..." > logs/run_all.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/slurm/env.sh

UNTIL=e2; FROM=lr; WORKERS=3; EXTRA=(); DRY=0; CKPTS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --reduced) EXTRA+=(--reduced); shift ;;
    --ckpt) CKPTS="$2"; read -r -a CK <<< "$2"; EXTRA+=(--ckpt "${CK[@]}"); shift 2 ;;
    --dry-run) DRY=1; EXTRA+=(--dry-run); shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || true)
[ "${NGPU:-0}" -ge 1 ] || NGPU=1
TOTAL=$((NGPU * WORKERS))
# each session logs into its own folder, so sessions sharing one project folder do not overwrite each other
LOG=logs/${CKPTS:+part_${CKPTS// /_}}
LOG=${LOG%/}
mkdir -p "$LOG"
echo "$(date '+%F %T')  GPUs: $NGPU, processes: $TOTAL, options: ${EXTRA[*]:-none}"

# run_stage NAME [run_grid args...]: TOTAL parallel shards spread over the GPUs; fails if any shard fails
run_stage() {
  local name="$1"; shift
  echo "$(date '+%F %T')  == $name =="
  local pids=() i
  for i in $(seq 1 "$TOTAL"); do
    CUDA_VISIBLE_DEVICES=$(( (i - 1) % NGPU )) pde_run python scripts/experiments/run_grid.py "$@" \
      --shard "$i" --num-shards "$TOTAL" "${EXTRA[@]}" > "$LOG/${name}_${i}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  tail -n 2 "$LOG"/"${name}"_*.log
  [ "$fail" -eq 0 ] || { echo "!! $name failed, see $LOG/${name}_*.log"; exit 1; }
}

select_lr() {
  [ "$DRY" -eq 1 ] && { echo "(dry run: would run select_lr.py)"; return; }
  pde_run python scripts/experiments/select_lr.py | tee -a "$LOG/select_lr.log"
}

# cells of THIS session's checkpoints (or all, without --ckpt) that still have no final LR
n_pending() {
  CKPTS="$CKPTS" pde_run python -c '
import json, os
t = json.load(open("outputs/lr_table.json"))
mine = {int(c) for c in os.environ["CKPTS"].split()}
print(sum(1 for x in t["pending"] + t["incomplete"] if not mine or x["ckpt"] in mine))'
}

# 1-2: LR sweep, then extra rounds for cells whose best LR is at the edge
if [ "$FROM" != e2 ]; then
for round in 1 2 3 4 5; do
  run_stage "lr_round$round" --exp lr
  select_lr
  [ "$DRY" -eq 1 ] && break
  [ "$(n_pending)" -eq 0 ] && break
  echo "$(date '+%F %T')  some cells need another LR (see above): round $((round + 1))"
done
if [ "$DRY" -eq 0 ] && [ "$(n_pending)" -ne 0 ]; then
  echo "!! some cells still have no final learning rate after 5 rounds: see $LOG/select_lr.log"; exit 1
fi
echo "$(date '+%F %T')  learning rates final for these checkpoints"
[ "$UNTIL" = lr ] && exit 0
fi

# 3: E2 (seeds 1-2; seed 0 is the E1 run) with E3 alongside on GPU 0
CUDA_VISIBLE_DEVICES=0 pde_run python scripts/experiments/run_grid.py --exp e3 --strict "${EXTRA[@]}" > "$LOG/e3.log" 2>&1 &
E3PID=$!
run_stage e2 --exp e2 --strict
wait "$E3PID" || { echo "!! e3 failed, see $LOG/e3.log"; exit 1; }
echo "$(date '+%F %T')  E1, E2 and E3 done for these checkpoints; next: zip outputs/runs and upload it to the shared Drive"
