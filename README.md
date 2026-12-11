# pretrain-depth-efficiency

**When does pretraining make multi-step reasoning cheap to learn?**
Final project for NYU DS-GA 1011 (Fundamentals of NLP).

We take 9 checkpoints saved during the pretraining of Pythia-160M (deduped), fine-tune each of them (SFT) with
16 / 64 / 256 / 1024 labeled examples per task on bAbI tasks 1, 2 and 3 (which need 1, 2 and 3 supporting facts),
and measure how the number of labeled examples needed to learn each kind of reasoning changes over pretraining.

| Research question | Answered by |
|---|---|
| **RQ1 When?** At what point in pretraining does each capability (1-fact retrieval, 2-hop chaining, 3-fact temporal tracking) become cheap to learn? Do they appear one after another or at the same time? | A1 |
| **RQ2 Real or shortcut?** Is the late progress on tasks 2 and 3 real multi-step reasoning, or simple shortcuts? | A2 (main), A4 (supporting) |
| **RQ3 Always better?** Does the last stretch of pretraining make the model harder to fine-tune? | A3 |

All three questions are answered from **one training grid** (E2) whose per-question test predictions are saved and
then analysed in different ways. E1 makes the learning-rate choice fair across checkpoints; E3 is a
question-removed baseline for RQ2.

## Repository layout

```
README.md, requirements.txt, pyproject.toml
src/pde/                  library code
  config.py               all constants: checkpoints, N values, seeds, learning rates, training settings, splits over machines
  babi.py                 bAbI parsing, nested per-seed sampling, fixed dev subset
  tracker.py              rule-based world-state tracker (not a model): who is where, who holds what, object paths
  shortcuts.py            shortcut rules S1/S2/S3 and the "shortcut-solvable" test labels
  errors.py               error-type classification (A4)
  formatting.py           prompt format, answer-only loss labels, sentence-level truncation of long stories
  evaluate.py             dev: candidate ranking accuracy; test: greedy generation exact match (+ ranking)
  train.py                one SFT run with early stopping; writes per-question predictions
  metrics.py              AULC, normalised gain G(t), t50, N*, bootstrap, logistic midpoint
  lrtable.py              learning-rate table I/O
scripts/
  data/                   download_babi.sh, prepare_babi.py, download_checkpoints.py, check_data.py   (E0)
  experiments/            run_grid.py (E0-E3 training jobs), select_lr.py (E1)
  analysis/               a1_timing.py, a2_shortcuts.py, a3_late.py, a4_errors.py   (A1-A4, CPU only)
  slurm/                  env.sh, setup_env.sh, run.sbatch, submit.sh   (NYU HPC environment / batch jobs)
  run_all.sh              all GPU stages back to back in one session
  setup_env.sh            one-command environment setup (Miniforge + Python 3.11 + requirements)
tests/                    unit tests and an end-to-end smoke test on synthetic bAbI data (CPU)
data/                     bAbI files used by every experiment (see data/README.md)
outputs/                  everything the scripts write: runs/, tables/, figures/, lr_table.json (see outputs/README.md)
```

## Setup

```bash
pip install -r requirements.txt
pip install -e .                 # optional; the scripts also add src/ to the path themselves
python -m pytest -q              # about one minute on CPU; everything should pass
```

GPUs: bf16 on A100 / L4 / A10 / H100; fp16 with loss scaling is selected automatically on T4 / V100.
On NYU HPC, put the Hugging Face cache on scratch (`export HF_HOME=/scratch/$USER/hf_cache`) and run the
download commands on a login node (compute nodes usually have no internet).

## Running the experiments

The pilot showed that one N=1024 run takes ~25 minutes on an A100 (3 processes sharing the GPU) and that lr 1e-4
fails for the fully pretrained model (3e-5: 99.8 / 90.5 / 80.9% on tasks 1/2/3). The plan is therefore:
9 checkpoints x N in {16, 64, 256, 1024} x 3 seeds, with the learning rate chosen separately for every
(checkpoint, N) cell.

| Stage | What | Runs |
|---|---|---|
| E0 | data check, pilot, learning-rate diagnostics | done |
| E1 | LR sweep: every (checkpoint, N) x {1e-5, 3e-5, 1e-4}, seed 0; same sweep for the E3 baseline; extra LRs for cells whose best LR is at the edge | 114 + extras |
| E2 | seeds 1 and 2 at each cell's chosen LR (seed 0 is the E1 run at that LR) | 72 |
| E3 | question removed (Kaushik & Lipton, 2018), step0 / step143000, N=1024, seeds 1 and 2 | 4 |

**Learning-rate rule.** Each cell takes the LR with the best dev accuracy (seed 0); every cell gets the same three
candidates (per-checkpoint tuning as in Springer et al., 2025, here also per N). If the best LR is the smallest or
largest one tried, the next value on the ladder 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 is added for that cell and
the choice repeats, so no cell is limited by the edge of the grid. Ties go to the smaller LR. `select_lr.py` warns
about any run that stopped at the step limit instead of by early stopping.

**One command per GPU session.** `scripts/run_all.sh` runs 3 processes per GPU and skips finished runs, so it can
always be re-run. `--ckpt` restricts it to some checkpoints; `config.PARTS` gives balanced splits.

```bash
# E1 on three GPU sessions (sessions can share one project folder: logs go to logs/part_<checkpoints>/)
nohup bash scripts/run_all.sh --until lr --ckpt "0 4000 143000"    > logs/e1_part1.out 2>&1 &
nohup bash scripts/run_all.sh --until lr --ckpt "256 16000 100000" > logs/e1_part2.out 2>&1 &
nohup bash scripts/run_all.sh --until lr --ckpt "1000 2000 64000"  > logs/e1_part3.out 2>&1 &
# when all three are done: write the full table once and share it
pde_run python scripts/experiments/select_lr.py
git add outputs/lr_table.json outputs/tables/lr_sweep.csv && git commit -m "Learning-rate table" && git push

# E2 + E3 (any machine, after git pull; fails loudly if a cell has no final LR)
nohup bash scripts/run_all.sh --from e2 > logs/e2.out 2>&1 &          # or one part per session with --ckpt
```

At the end, put every session's `outputs/runs/` into one folder (file names encode every setting, so nothing
clashes) and run `select_lr.py` once more there before the analyses: it must give the same table.

### A1-A4: analyses (CPU)

```bash
python scripts/analysis/a1_timing.py      # RQ1: t50 with CIs, differences between tasks, N*, main figure
python scripts/analysis/a2_shortcuts.py   # RQ2: baseline table, shortcut-solvable vs shortcut-fails curves and t50
python scripts/analysis/a3_late.py        # RQ3: trend over the last three checkpoints (64k, 100k, 143k)
python scripts/analysis/a4_errors.py      # error types and distance to the supporting facts
```

Tables go to `outputs/tables/` (csv) and figures to `outputs/figures/` (png + pdf). The default metric is greedy
exact match; `--metric rank` uses candidate-ranking accuracy instead.

### If time runs short

`--reduced` (run_all.sh or run_grid.py) keeps 6 of the 9 checkpoints.

## Running on NYU HPC Cloud Bursting (one interactive GPU session)

Course account `ds_ga_1011-2026fa`, 300 GPU hours per student. Everything (environment, data check, training) is done
in **one** Open OnDemand GPU session; an instance whose GPU stays idle for ~20 minutes is shut down automatically, so
start training right after the setup.

Session form: Number of GPUs `1`, Slurm Account `ds_ga_1011-2026fa`, Slurm Partition `c12m85-a100-1`,
Optional slurm options `--mem=64G`, root directory `home`, Number of hours `10`
(or partition `c24m170-a100-2` with 2 GPUs and 6 hours).

In a terminal inside the session:

```bash
git clone https://github.com/wz3191/pretrain-depth-efficiency && cd pretrain-depth-efficiency
bash scripts/setup_env.sh                   # ~10 min: Python 3.11 + PyTorch + requirements in ~/miniforge3 (env "pde")
source scripts/slurm/env.sh                 # every new terminal: activates the env
pde_run python -m pytest -q                 # ~1 minute
pde_run python scripts/data/check_data.py   # tracker 100% OK, answers single-token
# then the run_all.sh commands of "Running the experiments", started with nohup (no tmux on the nodes)
```

`run_all.sh` runs 3 training processes per GPU and chains the stages so the GPU never sits idle. If the session ends
early, open a new one and run the same command again: finished runs are skipped.
Batch jobs are also possible: `scripts/slurm/run.sbatch` and `scripts/slurm/submit.sh`.

## Shared training settings (`src/pde/config.py`)

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.01, gradient clipping 1.0, full fine-tuning |
| Batch | 32, as 4 micro-batches of 8 (gradient accumulation keeps memory at ~8 GB per process, so 3 processes fit on one A100 40 GB) |
| Learning rate | linear warm-up for 50 steps, then constant; value chosen per (checkpoint, N) in E1 |
| Early stopping | evaluate on dev (150 questions per task, shared by all runs) every 50 steps; stop after 6 evaluations without improvement, but never before 5 epochs without improvement (so slow learners such as step0 at N=1024 are not cut off on a plateau); at least 200 and at most 5000 steps; keep the best dev step |
| Loss | on the answer tokens and `<eos>` only |
| Input length | up to 2048 tokens; longer stories lose whole sentences from the start, the question is always kept (counts are logged in the meta file) |
| Evaluation | greedy generation on the test set (at most 3 tokens, stop at `<eos>` or a newline), first word vs gold; also the highest-scoring of the 6 candidate answers |

## Checklist before the main runs

- `check_data.py` part 2: the state tracker agrees with the official answers on **100%** of train, valid and test
  questions. If not, it prints the sentences it could not parse; add them to the patterns in `tracker.py`.
  The shortcut labels and the error types depend on the tracker.
- `check_data.py` part 3: every answer is a **single token** for the Pythia tokenizer (needed for ranking).
- `check_data.py` part 4: look at the p95 / max prompt length; adjust `--max-len` if needed.
- In every `meta.json`, `n_support_lost` should be 0 or close to 0.

## Reproducing the report

1. `data/babi/` is committed; the model checkpoints come from Hugging Face.
2. Per-question predictions (`outputs/runs/`, too large for git) are available at: **[link to be added]**.
   Unzip them into `outputs/runs/` and run the four analysis scripts to regenerate every table and figure.

## References

- Biderman et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. ICML.
- Weston et al. (2015). Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks.
- Springer et al. (2025). Overtrained Language Models Are Harder to Fine-Tune. ICML.
- Sun & Dredze (2025). Amuro & Char: Analyzing the Relationship between Pre-Training and Fine-Tuning of LLMs. RepL4NLP.
- Kaushik & Lipton (2018). How Much Reading Does Reading Comprehension Require? EMNLP.
- Dodge et al. (2020). Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping.
