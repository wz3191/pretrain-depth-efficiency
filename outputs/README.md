# Outputs

All scripts write here (override with the environment variable `PDE_RESULTS_DIR`).

| Path | Written by | In git? |
|---|---|---|
| `runs/{variant}_step{ckpt}_N{N}_s{seed}_lr{lr}.jsonl` | `scripts/experiments/run_grid.py` | yes (all E1, E2 and E3 runs) |
| `runs/*.meta.json` | same | yes |
| `diag_long/` | step0 no-early-stopping diagnostic (5000 steps, appendix) | yes |
| `lr_table.json` | `scripts/experiments/select_lr.py` | yes |
| `tables/*.csv` | `scripts/data/check_data.py`, `scripts/experiments/select_lr.py`, `scripts/analysis/*.py` (E2/E3 summaries: `scripts/analysis/e2_tables.py`; `rerun_step143000.csv` is a hand-kept record) | yes |
| `figures/*.png`, `figures/*.pdf` | `scripts/analysis/*.py` | yes |

A `.jsonl` file has one line per test question with the fields
`ckpt, N, seed, lr, variant, task, qid, gold, pred_gen, pred_rank`.
The matching `.meta.json` is written last, so its presence means the run finished.

## E2 results

- [`tables/e2-cells.csv`](tables/e2-cells.csv) summarizes test accuracy and sample standard deviation for E2 seeds 1 and 2 at each checkpoint and sample size. The generation columns also include the matching E1 seed 0 and the three-seed mean.
- [`tables/e2-runs.csv`](tables/e2-runs.csv) contains individual E2 run settings and metrics. Accuracy values are fractions between 0 and 1. `N` is the number of training examples per task.

These tables cover all 72 E2 runs across the 36 checkpoint–sample-size pairs. 

## E3 results

E3 is the question-removed baseline (Kaushik & Lipton, 2018): the same SFT setup with the question deleted from the prompt, at `step0` and `step143000`, `N=1024`. The two tables use the same columns as the E2 tables.

- [`tables/e3-cells.csv`](tables/e3-cells.csv) summarizes test accuracy and sample standard deviation for E3 seeds 1 and 2 at each checkpoint. The generation columns also include seed 0 (the E1 sweep run at the chosen learning rate, from `lr_sweep.csv`) and the three-seed mean. The `e2_` prefix in the column names here refers to seeds 1 and 2 of E3.
- [`tables/e3-runs.csv`](tables/e3-runs.csv) contains individual E3 run settings and metrics.

The learning rates come from `lr_noq` in `lr_table.json`: `3e-6` for `step0` and `3e-5` for `step143000`. Compare with the `N=1024` rows of `e2-cells.csv` to see how much accuracy depends on the question.

## Duplicate runs (step143000 E2 and E3)

Ten runs were executed twice with identical settings: E2 at `step143000`, N=16/64/1024, seeds 1 and 2, and E3
(question removed) at `step0` and `step143000`, seeds 1 and 2. The two executions differ only through GPU
non-determinism (bf16, non-deterministic kernels). By a rule fixed before looking at the numbers, **the execution
that finished first is the official one**: its predictions are in `runs/`, and `e2-*.csv` / `e3-*.csv` are computed
from them. The later execution is kept as [`tables/rerun_step143000.csv`](tables/rerun_step143000.csv) (same columns,
plus `experiment`) and is used only to report run-to-run variability: at `step143000`, N=1024 the two executions of
the same seed differ by up to about 20 points on Task 2, so fine-tuning the final checkpoint is unstable.

