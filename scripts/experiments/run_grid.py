"""Run the SFT jobs of one experiment on this GPU. Finished runs are skipped, so re-running is always safe.

    python scripts/experiments/run_grid.py --exp pilot     # E0: step0 + step143000, N=1024, seed 0, lr 1e-4
    python scripts/experiments/run_grid.py --exp lr        # E1: every (ckpt, N) x LRS, seed 0 (108 runs) + the same
                                                           #     sweep for E3 (6 runs), plus the extra LR of every
                                                           #     "pending" cell in lr_table.json
    python scripts/experiments/select_lr.py                # choose the LR of each cell (re-run after every lr round)
    python scripts/experiments/run_grid.py --exp e2        # E2: seeds 1-2 at each cell's chosen LR (seed 0 = E1 run)
    python scripts/experiments/run_grid.py --exp e3        # E3: question removed, step0/143000, N=1024, seeds 1-2 at
                                                           #     its own chosen LR (seed 0 = sweep run)
    add --dry-run to list the jobs; --reduced for the emergency plan (6 checkpoints)

Every run trains for a fixed budget (config.TRAIN_STEPS) and keeps its best dev step; a run whose best step is in
the last 20% of its budget is re-run right away with twice the steps (config.EXTEND_IF_BEST_AFTER).

Splitting the work (filters are applied in this order):
    --ckpt 0 4000 143000       only these checkpoints
    --N 16 64                  only these N
    --shard i --num-shards M   every M-th remaining job, starting at the i-th (i = 1..M)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pde import config, lrtable  # noqa: E402
from pde.train import load_data, run_name, run_one  # noqa: E402


def read_meta(job) -> dict | None:
    p = config.RUNS_DIR / f"{run_name(*job)}.meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def is_finished(job) -> bool:
    m = read_meta(job)
    return m is not None and lrtable.finished(m)


def jobs_for(exp: str, reduced: bool, only=None, only_n=None, variant=None):
    ckpts = config.REDUCED_CHECKPOINTS if reduced else config.CHECKPOINTS
    if only:
        ckpts = tuple(c for c in ckpts if c in set(only))
    ns = tuple(n for n in config.N_VALUES if not only_n or n in set(only_n))
    table = lrtable.load()
    jobs, missing = [], []
    if exp == "pilot":
        jobs = [("full", c, 1024, 0, 1e-4) for c in (0, 143000)]
    elif exp == "lr":
        jobs = [("full", c, n, 0, lr) for c in ckpts for n in ns for lr in config.LRS]
        # E3 baseline gets its own LR sweep too (same candidates), so it is not handicapped by a borrowed LR
        if config.E3_N in ns:
            jobs += [("noq", c, config.E3_N, 0, lr) for c in config.E3_CHECKPOINTS if c in ckpts
                     for lr in config.LRS]
        for p in (table or {}).get("pending", []):
            if p["ckpt"] in ckpts and p["N"] in ns:
                jobs.append((p.get("variant", "full"), p["ckpt"], p["N"], 0, p["add_lr"]))
    elif exp == "e3":
        for c in config.E3_CHECKPOINTS:
            if c not in ckpts or config.E3_N not in ns:
                continue
            lr = lrtable.lr_for(table, c, config.E3_N, variant="noq")
            if lr is None:
                missing.append(f"noq step{c} N={config.E3_N}")
                continue
            jobs += [("noq", c, config.E3_N, s, lr) for s in config.SEEDS if s != 0]   # seed 0 = sweep run
    elif exp == "e2":
        for c in ckpts:
            for n in ns:
                lr = lrtable.lr_for(table, c, n)
                if lr is None:
                    missing.append(f"step{c} N={n}")
                    continue
                jobs += [("full", c, n, s, lr) for s in config.SEEDS if s != 0]  # seed 0 = sweep run
    else:
        raise ValueError(exp)
    if variant:                                   # e.g. E1 jobs of the main grid vs the E3 (noq) sweep job
        jobs = [j for j in jobs if j[0] == variant]
        missing = [m for m in missing if m.startswith("noq ") == (variant == "noq")]
    return jobs, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["pilot", "lr", "e2", "e3"])
    ap.add_argument("--ckpt", type=int, nargs="+", help="only these checkpoints (steps)")
    ap.add_argument("--N", type=int, nargs="+", help="only these N")
    ap.add_argument("--variant", choices=["full", "noq"], help="only the main grid (full) or only E3 (noq)")
    ap.add_argument("--shard", type=int, default=1, help="1-based shard index (with --num-shards)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strict", action="store_true", help="e2/e3: fail if any cell has no final LR yet")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    a = ap.parse_args()

    jobs, missing = jobs_for(a.exp, a.reduced, a.ckpt, a.N, a.variant)
    if not 1 <= a.shard <= a.num_shards:
        ap.error("--shard must be between 1 and --num-shards")
    done = [j for j in jobs if is_finished(j)]
    todo = [j for j in jobs if j not in done]
    # balance the shards: deal the remaining jobs out largest-N first (N=1024 runs take ~5x longer than N=16)
    todo.sort(key=lambda j: (-j[2], j[1], j[3], j[4], j[0]))
    todo = [j for i, j in enumerate(todo) if i % a.num_shards == a.shard - 1]
    print(f"{a.exp}: {len(jobs)} jobs in total, {len(done)} already done, {len(todo)} to run in shard {a.shard}")
    if missing:
        print("waiting for a learning rate (skipped for now):", ", ".join(missing))
        if a.strict and not a.dry_run:
            sys.exit("!! these cells have no final learning rate in outputs/lr_table.json: run E1 first / git pull")
    if a.dry_run:
        for j in todo:
            print("  ", run_name(*j))
        return
    if not todo:
        return
    data = load_data()
    for i, (variant, c, n, s, lr) in enumerate(todo, 1):
        t = time.time()
        steps = config.TRAIN_STEPS
        old = read_meta((variant, c, n, s, lr))
        if old is not None and lrtable.fixed_budget(old):        # interrupted extension: continue from its budget
            steps = old["max_steps"] * (2 if lrtable.needs_more_steps(old) else 1)
        while True:
            meta = run_one(c, n, s, lr, data, variant=variant, max_len=a.max_len, micro_batch=a.micro_batch,
                           min_steps=steps, max_steps=steps, overwrite=True)
            if not lrtable.needs_more_steps(meta):
                break
            print(f"  {meta['name']}: best dev step {meta['best_step']} of {steps} -> extending to {2 * steps} steps",
                  flush=True)
            steps *= 2
        acc = " ".join(f"T{k}={meta['test_acc'][f'task{k}_gen']:.3f}" for k in config.TASKS)
        print(f"[{i}/{len(todo)}] {meta['name']}  best_step={meta['best_step']}  dev={meta['dev_acc']:.3f}  "
              f"{acc}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
