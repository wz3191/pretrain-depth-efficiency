# Outputs

All scripts write here (override with the environment variable `PDE_RESULTS_DIR`).

| Path | Written by | In git? |
|---|---|---|
| `runs/{variant}_step{ckpt}_N{N}_s{seed}_lr{lr}.jsonl` | `scripts/experiments/run_grid.py` | no (large): zip the folder and link it from the top-level README |
| `runs/*.meta.json` | same | no (shipped in the same zip) |
| `lr_table.json` | `scripts/experiments/select_lr.py` | yes |
| `tables/*.csv` | `scripts/data/check_data.py`, `scripts/experiments/select_lr.py`, `scripts/analysis/*.py` | yes |
| `figures/*.png`, `figures/*.pdf` | `scripts/analysis/*.py` | yes |

A `.jsonl` file has one line per test question with the fields
`ckpt, N, seed, lr, variant, task, qid, gold, pred_gen, pred_rank`.
The matching `.meta.json` is written last, so its presence means the run finished.

## E2 results

- [`tables/e2-cells.csv`](tables/e2-cells.csv) summarizes test accuracy and sample standard deviation for E2 seeds 1 and 2 at each checkpoint and sample size. The generation columns also include the matching E1 seed 0 and the three-seed mean.
- [`tables/e2-runs.csv`](tables/e2-runs.csv) contains individual E2 run settings and metrics. Accuracy values are fractions between 0 and 1. `N` is the number of training examples per task.

These tables cover 66 completed runs across 33 checkpoint–sample-size pairs. The six E2 runs for `step143000` at `N=16`, `64`, and `1024` are outside this batch. The finalized learning rate for each of those three pairs is `3e-6`.
