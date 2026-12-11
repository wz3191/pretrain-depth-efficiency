#!/usr/bin/env bash
# Run the GPU stages back to back inside ONE interactive GPU session, so the GPU is never idle between stages
# (Cloud Bursting shuts down instances whose GPU stays idle for ~20 minutes).
#
#   bash scripts/run_all.sh --until lr         # LR selection: 9 checkpoints x 3 LRs at N=256 (27 runs) + select_lr.py
#   bash scripts/run_all.sh --from check       # E1a: is the N=256 LR choice also (near-)best at N=16 and N=1024?
#   bash scripts/run_all.sh --from e2          # main grid E2 (+ E3 alongside); needs outputs/lr_table.json (git pull)
#   bash scripts/run_all.sh                    # both
#   bash scripts/run_all.sh --workers 2        # processes per GPU (default 3; a 160M model is small)
#   bash scripts/run_all.sh --reduced          # emergency plan (6 checkpoints)
#   bash scripts/run_all.sh --dry-run          # list what would run
#
# Safe to re-run at any time: finished runs are skipped. Run it inside tmux (or with nohup) so it survives a closed
# browser tab:   tmux new -s pde   ->   bash scripts/run_all.sh   ->   Ctrl-b d  (reattach: tmux attach -t pde)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/slurm/env.sh

UNTIL=e2; FROM=lr; WORKERS=3; EXTRA=(); DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --reduced) EXTRA+=(--reduced); shift ;;
    --dry-run) DRY=1; EXTRA+=(--dry-run); shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || true)
[ "${NGPU:-0}" -ge 1 ] || NGPU=1
TOTAL=$((NGPU * WORKERS))
mkdir -p logs
echo "$(date '+%F %T')  GPUs: $NGPU, processes: $TOTAL, stop after: $UNTIL"

# run_stage NAME [run_grid args...]: TOTAL parallel shards spread over the GPUs; fails if any shard fails
run_stage() {
  local name="$1"; shift
  echo "$(date '+%F %T')  == $name =="
  local pids=() i
  for i in $(seq 1 "$TOTAL"); do
    CUDA_VISIBLE_DEVICES=$(( (i - 1) % NGPU )) pde_run python scripts/experiments/run_grid.py "$@" \
      --shard "$i" --num-shards "$TOTAL" "${EXTRA[@]}" > "logs/${name}_${i}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  tail -n 2 logs/"${name}"_*.log
  [ "$fail" -eq 0 ] || { echo "!! $name failed, see logs/${name}_*.log"; exit 1; }
}

select_lr() {
  [ "$DRY" -eq 1 ] && { echo "(dry run: would run select_lr.py)"; return; }
  pde_run python scripts/experiments/select_lr.py | tee -a logs/select_lr.log
}

# LR robustness check (E1a): does the LR chosen at N=256 stay (near-)best at N=16 and N=1024?
# 3 checkpoints (0, 4000, 143000) x N {16, 256, 1024} x 3 LRs; runs already done are skipped
if [ "$FROM" = check ]; then
  run_stage e1a --exp e1a
  select_lr
  echo "$(date '+%F %T')  E1a check done: see the 'E1a check' table in logs/select_lr.log"
  exit 0
fi

# current plan (after the pilot): LR selection on all checkpoints at N=256, then E2 (+ E3 alongside)
if [ "$FROM" != e2 ]; then
  run_stage lr --exp lr
  select_lr
  [ "$UNTIL" = lr ] && exit 0
fi

[ "$DRY" -eq 1 ] || [ -f outputs/lr_table.json ] || { echo "outputs/lr_table.json missing: git pull (or run the lr stage first)"; exit 1; }
CUDA_VISIBLE_DEVICES=0 pde_run python scripts/experiments/run_grid.py --exp e3 "${EXTRA[@]}" > logs/e3.log 2>&1 &
E3PID=$!
run_stage e2 --exp e2
wait "$E3PID" || { echo "!! e3 failed, see logs/e3.log"; exit 1; }
echo "$(date '+%F %T')  E2 and E3 done; next: zip outputs/runs and share it, then the analysis scripts (CPU)"
