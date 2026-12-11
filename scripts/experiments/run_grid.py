"""Run the SFT jobs of one experiment on one GPU card. Finished runs are skipped, so re-running is always safe
(e.g. re-run e2 later to pick up checkpoints whose learning rate was not chosen yet).

    python scripts/experiments/run_grid.py --exp pilot                 # E0: step0 + step143000, N=1024, seed 0, lr 1e-4
    python scripts/experiments/run_grid.py --exp lr                    # E1 (current plan): 9 ckpts x 3 LRs at N=256 (27 runs)
    python scripts/experiments/run_grid.py --exp e1a                   # E1a: 3 ckpts x N{16,256,1024} x 3 LRs (27 runs, 9 shared with lr)
    python scripts/experiments/select_lr.py                            # decide (after E1a), again after E1b
    python scripts/experiments/run_grid.py --exp e1b --all-n           # E1b fallback: every ckpt x every N x 3 LRs (only if E1a fails)
    python scripts/experiments/run_grid.py --exp e3                    # E3: question removed, step0/143000, N=1024, 3 seeds (6 runs)
    python scripts/experiments/run_grid.py --exp e2                    # E2: 9 ckpts x 4 N x 3 seeds (108 runs)
    add --dry-run to list the jobs; --reduced for the emergency plan (6 checkpoints)

Splitting the work across GPUs / Slurm jobs (combine freely; all filters are applied in this order):
    --ckpt 4000 16000         only these checkpoints
    --card K                  e2: the card's 5 checkpoints (config.CARDS); other experiments: every 3rd job
    --shard i --num-shards M  every M-th remaining job, starting at the i-th (i = 1..M)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pde import config, lrtable  # noqa: E402
from pde.train import load_data, run_name, run_one  # noqa: E402


def jobs_for(exp: str, reduced: bool, all_n: bool):
    ckpts = config.REDUCED_CHECKPOINTS if reduced else config.CHECKPOINTS
    seeds = config.SEEDS
    lrs = config.LRS
    table = lrtable.load()
    jobs, missing = [], []
    if exp == "pilot":
        jobs = [("full", c, 1024, 0, 1e-4) for c in (0, 143000)]
    elif exp == "lr":
        # learning-rate selection: every checkpoint x every candidate LR at N=256, seed 0
        jobs = [("full", c, config.LR_SELECT_N, 0, lr) for c in ckpts for lr in lrs]
    elif exp == "e1a":
        jobs = [("full", c, n, 0, lr) for c in config.E1A_CHECKPOINTS for n in config.E1A_N for lr in lrs]
    elif exp == "e1b":
        ns = config.N_VALUES if all_n else (config.LR_SELECT_N,)
        jobs = [("full", c, n, 0, lr) for c in ckpts for n in ns for lr in lrs
                if all_n or c not in config.E1A_CHECKPOINTS]
    elif exp == "e3":
        for c in config.E3_CHECKPOINTS:
            lr = lrtable.lr_for(table, c, config.E3_N)
            if lr is None:
                missing.append(f"step{c} (needs its learning rate: select_lr.py)")
                continue
            jobs += [("noq", c, config.E3_N, s, lr) for s in seeds]
    elif exp == "e2":
        for c in ckpts:
            for n in config.N_VALUES:
                lr = lrtable.lr_for(table, c, n)
                if lr is None:
                    missing.append(f"step{c} N={n}")
                    continue
                jobs += [("full", c, n, s, lr) for s in seeds]
    else:
        raise ValueError(exp)
    return jobs, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["pilot", "lr", "e1a", "e1b", "e2", "e3"])
    ap.add_argument("--card", type=int, choices=sorted(config.CARDS), help="omit to run every job here")
    ap.add_argument("--ckpt", type=int, nargs="+", help="only these checkpoints (steps)")
    ap.add_argument("--shard", type=int, default=1, help="1-based shard index (with --num-shards)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--all-n", action="store_true", help="e1b: sweep LRs at every N (if E1a found sensitivity)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    a = ap.parse_args()

    jobs, missing = jobs_for(a.exp, a.reduced, a.all_n)
    if not 1 <= a.shard <= a.num_shards:
        ap.error("--shard must be between 1 and --num-shards")
    if a.ckpt:
        jobs = [j for j in jobs if j[1] in set(a.ckpt)]
    if a.card:
        if a.exp == "e2":
            jobs = [j for j in jobs if j[1] in config.CARDS[a.card]]
        else:
            jobs = [j for i, j in enumerate(jobs) if i % len(config.CARDS) == a.card - 1]
    todo = [j for j in jobs if not (config.RUNS_DIR / f"{run_name(j[0], j[1], j[2], j[3], j[4])}.meta.json").exists()]
    jobs = [j for i, j in enumerate(jobs) if i % a.num_shards == a.shard - 1]
    todo = [j for j in todo if j in jobs]
    print(f"{a.exp}: {len(jobs)} jobs selected, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if missing:
        print("waiting for a learning rate (skipped for now):", ", ".join(missing))
    if a.dry_run:
        for j in todo:
            print("  ", run_name(*j))
        return
    if not todo:
        return
    data = load_data()
    for i, (variant, c, n, s, lr) in enumerate(todo, 1):
        t = time.time()
        meta = run_one(c, n, s, lr, data, variant=variant, max_len=a.max_len, micro_batch=a.micro_batch)
        acc = " ".join(f"T{k}={meta['test_acc'][f'task{k}_gen']:.3f}" for k in config.TASKS)
        print(f"[{i}/{len(todo)}] {meta['name']}  best_step={meta['best_step']}  dev={meta['dev_acc']:.3f}  "
              f"{acc}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
