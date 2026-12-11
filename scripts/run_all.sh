#!/usr/bin/env bash
# Run the GPU stages back to back inside ONE interactive GPU session, so the GPU is never idle between stages
# (Cloud Bursting shuts down instances whose GPU stays idle for ~20 minutes).
#
#   bash scripts/run_all.sh --until lr         # learning rates: E1 (9 ckpts x 3 LRs at N=256) + E1a check
#                                              #   (+ E1b fallback if the check fails) -> outputs/lr_table.json
#   bash scripts/run_all.sh --from e2          # main grid E2 (+ E3 alongside); needs the final outputs/lr_table.json
#   bash scripts/run_all.sh --from e2 --ckpt "16000 64000 100000 143000"   # only these checkpoints (split E2
#                                              #   over two machines: the other machine runs the other checkpoints)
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
    --ckpt) read -r -a CK <<< "$2"; EXTRA+=(--ckpt "${CK[@]}"); shift 2 ;;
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

lr_mode() { python3 -c 'import json;print(json.load(open("outputs/lr_table.json"))["mode"])' 2>/dev/null || echo none; }

# learning rates (must be final before E2 starts):
#   E1   every checkpoint x 3 LRs at N=256
#   E1a  check on step0/4000/143000: full LR grid also at N=16 and N=1024
#   E1b  fallback, only if E1a finds the N=256 choice > 1 dev point worse somewhere: LR grid at every (checkpoint, N)
if [ "$FROM" != e2 ]; then
  [ "$FROM" = check ] || run_stage lr --exp lr
  run_stage e1a --exp e1a
  select_lr
  if [ "$DRY" -eq 0 ] && [ "$(lr_mode)" = per_ckpt_N ]; then
    echo "$(date '+%F %T')  E1a: best LR depends on N -> E1b fallback (LR per checkpoint and N)"
    run_stage e1b --exp e1b --all-n
    select_lr
  fi
  echo "$(date '+%F %T')  learning rates final (mode: $(lr_mode)); push outputs/lr_table.json"
  [ "$UNTIL" = lr ] && exit 0
fi

[ "$DRY" -eq 1 ] || [ -f outputs/lr_table.json ] || { echo "outputs/lr_table.json missing: git pull (or run the lr stage first)"; exit 1; }
CUDA_VISIBLE_DEVICES=0 pde_run python scripts/experiments/run_grid.py --exp e3 "${EXTRA[@]}" > logs/e3.log 2>&1 &
E3PID=$!
run_stage e2 --exp e2
wait "$E3PID" || { echo "!! e3 failed, see logs/e3.log"; exit 1; }
echo "$(date '+%F %T')  E2 and E3 done; next: zip outputs/runs and share it, then the analysis scripts (CPU)"
