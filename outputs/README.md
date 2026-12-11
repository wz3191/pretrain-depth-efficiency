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
