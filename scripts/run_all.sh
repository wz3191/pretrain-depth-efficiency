#!/usr/bin/env bash
# Run every GPU stage back to back on this machine's GPU(s). Steps (for the selected checkpoints / N):
#   1. E1  LR sweep: every (checkpoint, N) x {1e-5, 3e-5, 1e-4}, seed 0 (+ the same sweep for the E3 baseline)
#   2. select_lr.py: each cell takes its best LR on dev; a cell whose best LR is at the edge of what was tried
#      gets the next LR on the ladder, and steps 1-2 repeat until every cell is final
#   3. E2  seeds 1 and 2 at each cell's LR (seed 0 is the E1 run) + E3 (question removed) seeds 1 and 2
# Every run: fixed budget of config.TRAIN_STEPS steps, best dev step kept (re-run with 2x steps if the best step
# is in the last 20%).
#
#   bash scripts/run_all.sh --ckpt "0" --N "1024"      # one cell: what each Slurm job of submit.sh runs
#   bash scripts/run_all.sh                            # everything on this machine
#   bash scripts/run_all.sh --until lr                 # stop after the learning rates are final
#   bash scripts/run_all.sh --from e2                  # E2 + E3 only (needs the final outputs/lr_table.json)
#   bash scripts/run_all.sh --workers 2                # processes per GPU (default: 3 on a 40 GB GPU, 2 on 24 GB)
#   bash scripts/run_all.sh --dry-run                  # list what would run
#
# Safe to re-run at any time: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/slurm/env.sh

UNTIL=e2; FROM=lr; WORKERS=""; EXTRA=(); DRY=0; CKPTS=""; NS=""; VARIANT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --reduced) EXTRA+=(--reduced); shift ;;
    --ckpt) CKPTS="$2"; read -r -a CK <<< "$2"; EXTRA+=(--ckpt "${CK[@]}"); shift 2 ;;
    --N) NS="$2"; read -r -a NN <<< "$2"; EXTRA+=(--N "${NN[@]}"); shift 2 ;;
    --variant) VARIANT="$2"; EXTRA+=(--variant "$2"); shift 2 ;;
    --dry-run) DRY=1; EXTRA+=(--dry-run); shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

# GPUs this job may use: the ones Slurm assigned (CUDA_VISIBLE_DEVICES), else every GPU nvidia-smi lists
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
else
  read -r -a GPUS <<< "$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
fi
[ "${#GPUS[@]}" -ge 1 ] || GPUS=(0)
NGPU=${#GPUS[@]}
if [ -z "$WORKERS" ]; then          # ~8 GB per process: 3 on a 40 GB GPU (A100), 2 on a 24 GB GPU (L4)
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1 || true)
  MEM=${MEM:-40000}
  if [ "$MEM" -ge 38000 ]; then WORKERS=3; elif [ "$MEM" -ge 20000 ]; then WORKERS=2; else WORKERS=1; fi
fi
TOTAL=$((NGPU * WORKERS))
# each job logs into its own folder, so jobs sharing one project folder do not overwrite each other
TAG="${CKPTS:+ckpt_${CKPTS// /_}}${NS:+_N_${NS// /_}}${VARIANT:+_$VARIANT}"
LOG="logs/${TAG:-all}"
mkdir -p "$LOG"
echo "$(date '+%F %T')  GPUs: ${GPUS[*]}, processes: $TOTAL, options: ${EXTRA[*]:-none}, logs: $LOG"

# run_stage NAME [run_grid args...]: TOTAL parallel shards spread over the GPUs; fails if any shard fails
run_stage() {
  local name="$1"; shift
  echo "$(date '+%F %T')  == $name =="
  local pids=() i
  for i in $(seq 1 "$TOTAL"); do
    CUDA_VISIBLE_DEVICES=${GPUS[$(( (i - 1) % NGPU ))]} pde_run python scripts/experiments/run_grid.py "$@" \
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

# cells of THIS job's checkpoints / N (or all) that still have no final LR
n_pending() {
  CKPTS="$CKPTS" NS="$NS" VARIANT="$VARIANT" pde_run python -c '
import json, os
t = json.load(open("outputs/lr_table.json"))
ck = {int(c) for c in os.environ["CKPTS"].split()}
ns = {int(n) for n in os.environ["NS"].split()}
v = os.environ["VARIANT"]
print(sum(1 for x in t["pending"] + t["incomplete"]
          if (not ck or x["ckpt"] in ck) and (not ns or x["N"] in ns) and (not v or x.get("variant", "full") == v)))'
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
CUDA_VISIBLE_DEVICES=${GPUS[0]} pde_run python scripts/experiments/run_grid.py --exp e3 --strict "${EXTRA[@]}" > "$LOG/e3.log" 2>&1 &
E3PID=$!
run_stage e2 --exp e2 --strict
wait "$E3PID" || { echo "!! e3 failed, see $LOG/e3.log"; exit 1; }
echo "$(date '+%F %T')  E1, E2 and E3 done for these checkpoints; next: zip outputs/runs and upload it to the shared Drive"
