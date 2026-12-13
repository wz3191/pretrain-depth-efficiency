"""Summary tables of E2 and E3 (seeds 1 and 2 at each cell's chosen learning rate, plus seed 0 from E1).

    python scripts/analysis/e2_tables.py

Writes, from the committed runs (outputs/runs/*.meta.json) and the learning-rate table (outputs/lr_table.json):
    tables/e2-runs.csv    one row per E2 run (main grid, seeds 1 and 2)
    tables/e2-cells.csv   one row per (checkpoint, N): mean and sample sd over seeds 1-2, seed 0, three-seed mean
    tables/e3-runs.csv    same as e2-runs.csv for E3 (question removed, step0 / step143000, N=1024)
    tables/e3-cells.csv   same as e2-cells.csv for E3 (the "e2_" prefix in the column names means seeds 1 and 2)
Accuracies are fractions between 0 and 1. tables/rerun_step143000.csv (a duplicate execution of ten runs, see
outputs/README.md) is a record kept by hand and is not written here.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pde import config, lrtable  # noqa: E402

RUN_COLS = ["checkpoint", "N", "seed", "lr", "train_steps", "best_dev_step", "dev_accuracy", "support_lost",
            "task1_gen", "task1_rank", "task2_gen", "task2_rank", "task3_gen", "task3_rank"]


def load_metas():
    metas = [json.loads(p.read_text()) for p in config.RUNS_DIR.glob("*.meta.json")]
    return [m for m in metas if lrtable.finished(m)]


def find(metas, variant, ckpt, n, seed, lr):
    hits = [m for m in metas if m["variant"] == variant and m["ckpt"] == ckpt and m["N"] == n
            and m["seed"] == seed and abs(m["lr"] - lr) < 1e-12]
    if len(hits) != 1:
        sys.exit(f"expected one finished run for {variant} step{ckpt} N={n} seed {seed} lr {lr:g}, found {len(hits)}")
    return hits[0]


def run_row(m):
    a = m["test_acc"]
    return {"checkpoint": m["ckpt"], "N": m["N"], "seed": m["seed"], "lr": f"{m['lr']:g}",
            "train_steps": m["max_steps"], "best_dev_step": m["best_step"], "dev_accuracy": m["dev_acc"],
            "support_lost": m["n_support_lost"],
            **{f"task{k}_{w}": a[f"task{k}_{w}"] for k in config.TASKS for w in ("gen", "rank")}}


def cell_row(ckpt, n, lr, seeds12, seed0):
    row = {"checkpoint": ckpt, "N": n, "lr": f"{lr:g}", "e2_seed_count": len(seeds12)}
    for k in config.TASKS:
        gen = [m["test_acc"][f"task{k}_gen"] for m in seeds12]
        rank = [m["test_acc"][f"task{k}_rank"] for m in seeds12]
        g0 = seed0["test_acc"][f"task{k}_gen"]
        row[f"task{k}_gen_e2_mean"] = statistics.mean(gen)
        row[f"task{k}_gen_e2_sd"] = statistics.stdev(gen)
        row[f"task{k}_rank_e2_mean"] = statistics.mean(rank)
        row[f"task{k}_rank_e2_sd"] = statistics.stdev(rank)
        row[f"task{k}_gen_seed0"] = g0
        row[f"task{k}_gen_all3_mean"] = statistics.mean(gen + [g0])
    return row


def write(name, rows):
    path = config.TABLES_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"  saved tables/{name}.csv ({len(rows)} rows)")


def main():
    table = lrtable.load()
    if table is None:
        sys.exit("outputs/lr_table.json missing")
    metas = load_metas()
    plans = (("e2", "full", [(c, n) for c in config.CHECKPOINTS for n in config.N_VALUES]),
             ("e3", "noq", [(c, config.E3_N) for c in config.E3_CHECKPOINTS]))
    for name, variant, cells in plans:
        runs, cell_rows = [], []
        for c, n in cells:
            lr = lrtable.lr_for(table, c, n, variant)
            if lr is None:
                sys.exit(f"no learning rate for {variant} step{c} N={n} in lr_table.json")
            seeds12 = [find(metas, variant, c, n, s, lr) for s in config.SEEDS if s != 0]
            runs += [run_row(m) for m in seeds12]
            cell_rows.append(cell_row(c, n, lr, seeds12, find(metas, variant, c, n, 0, lr)))
        write(f"{name}-runs", runs)
        write(f"{name}-cells", cell_rows)


if __name__ == "__main__":
    main()
