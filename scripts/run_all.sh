#!/usr/bin/env bash
# Run the GPU stages back to back inside ONE interactive GPU session, so the GPU is never idle between stages
# (Cloud Bursting shuts down instances whose GPU stays idle for ~20 minutes).
#
#   bash scripts/run_all.sh --until pilot      # pilot only (~10-15 min), then inspect the results
#   bash scripts/run_all.sh                    # everything: pilot -> E1a -> select LR -> E1b + E3 -> select LR -> E2
#                                              #   -> analyses A1-A4
#   bash scripts/run_all.sh --workers 2        # processes per GPU (default 3; a 160M model is small)
#   bash scripts/run_all.sh --reduced          # reduced plan (9 checkpoints, 2 seeds, 3 learning rates)
#   bash scripts/run_all.sh --dry-run          # list what would run
#
# Safe to re-run at any time: finished runs are skipped. Run it inside tmux (or with nohup) so it survives a closed
# browser tab:   tmux new -s pde   ->   bash scripts/run_all.sh   ->   Ctrl-b d  (reattach: tmux attach -t pde)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/slurm/env.sh

UNTIL=e2; WORKERS=3; EXTRA=(); DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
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

run_stage pilot --exp pilot
[ "$UNTIL" = pilot ] && exit 0

run_stage e1a --exp e1a
select_lr
[ "$UNTIL" = e1a ] && exit 0

# E1b and E3 together: E3 only needs the E1a learning rates
CUDA_VISIBLE_DEVICES=0 pde_run python scripts/experiments/run_grid.py --exp e3 "${EXTRA[@]}" > logs/e3.log 2>&1 &
E3PID=$!
run_stage e1b --exp e1b
wait "$E3PID" || { echo "!! e3 failed, see logs/e3.log"; exit 1; }
select_lr
if [ "$DRY" -eq 0 ] && grep -q '"mode": "per_ckpt_N"' outputs/lr_table.json; then
  echo "best learning rate depends on N: sweeping every N (E1b --all-n)"
  run_stage e1b_alln --exp e1b --all-n
  select_lr
fi
[ "$UNTIL" = e1b ] && exit 0

run_stage e2 --exp e2
echo "$(date '+%F %T')  all GPU stages done; running the analyses"
[ "$DRY" -eq 1 ] && exit 0
for a in a1_timing a2_shortcuts a3_late a4_errors; do
  pde_run python "scripts/analysis/$a.py" > "logs/$a.log" 2>&1 || echo "!! $a failed, see logs/$a.log (training results are safe)"
done
echo "$(date '+%F %T')  done: tables in outputs/tables/, figures in outputs/figures/, logs in logs/"
