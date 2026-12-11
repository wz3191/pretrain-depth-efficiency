# pretrain-depth-efficiency

**When does pretraining make multi-step reasoning cheap to learn?**
Final project for NYU DS-GA 1011 (Fundamentals of NLP).

We take 15 checkpoints saved during the pretraining of Pythia-160M (deduped), fine-tune each of them (SFT) with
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
  config.py               all constants: checkpoints, N values, seeds, learning rates, training settings, GPU split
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

**Current plan (after the pilot).** The pilot showed that one N=1024 run takes ~25 minutes on an A100 and that
lr 1e-4 fails for the fully pretrained model (3e-5: 99.8 / 90.5 / 80.9% on tasks 1/2/3). The grid was therefore
reduced to 9 checkpoints and learning rates {1e-5, 3e-5, 1e-4}, chosen per checkpoint at N=256 (3 seeds kept). E1a checks that choice at N=16 and N=1024 on step0/4000/143000; if it is more than 1 dev point off anywhere, the fallback E1b picks the learning rate per (checkpoint, N) for every checkpoint. `run_all.sh --until lr` does all of this
(`--exp lr`); E1a/E1b below describe the original, larger design and are kept for reference.

### E0: data, checkpoints, pilot

```bash
bash scripts/data/download_babi.sh             # data/babi/ (9 files, a few MB)
python scripts/data/check_data.py              # must pass, see the checklist below
python scripts/data/download_checkpoints.py    # 15 checkpoints (~6 GB); --card K for one card's 5
python scripts/experiments/run_grid.py --exp pilot    # step0 and step143000, N=1024, seed 0, lr 1e-4 (2 runs)
```

From the pilot, check that (1) step143000 is clearly better than step0 on all three tasks, (2) the run time
(`train_seconds` in `outputs/runs/*.meta.json`) to update the time estimate, and (3) that step143000 on task 3 is
above the shortcut rules (part 5 of `check_data.py`); if not, discuss switching to Pythia-410M.

### E1: learning-rate selection

```bash
python scripts/experiments/run_grid.py --exp e1a --card K   # 36 runs over 3 cards
python scripts/experiments/select_lr.py                      # prints the E1a check, writes outputs/lr_table.json
python scripts/experiments/run_grid.py --exp e1b --card K   # the other 12 checkpoints at N=256 (48 runs)
python scripts/experiments/select_lr.py                      # run again to complete the table
```

Each checkpoint gets the same budget: 3 learning rates {1e-5, 3e-5, 1e-4}, chosen by dev accuracy at N=256,
seed 0 (per-checkpoint tuning follows Springer et al., 2025). E1a checks that this choice is also within one
accuracy point of the best learning rate at N=16 and N=1024. If it is not, `select_lr.py` switches to one learning
rate per (checkpoint, N); then run `run_grid.py --exp e1b --all-n`.

### E3: question-removed baseline (after E1a; can run in parallel with E1b and E2)

```bash
python scripts/experiments/run_grid.py --exp e3 --card 2    # step0 / step143000, N=1024, 3 seeds (6 runs)
```

### E2: main grid

```bash
python scripts/experiments/run_grid.py --exp e2 --card K    # 3 checkpoints x 4 N x 3 seeds = 36 runs per card
```

A checkpoint's E2 runs can start as soon as its learning rate is chosen: re-run `select_lr.py` and then the command
above; finished runs are skipped. Add `--dry-run` to list pending jobs.

| Card | Checkpoints (steps) |
|---|---|
| 1 | 0, 256, 2000, 16000, 100000 |
| 2 | 64, 1000, 8000, 64000, 120000 |
| 3 | 512, 4000, 32000, 80000, 143000 |

At the end, copy everyone's `outputs/runs/` into one folder; file names encode every setting, so nothing clashes.

### A1-A4: analyses (CPU)

```bash
python scripts/analysis/a1_timing.py      # RQ1: t50 with CIs, differences between tasks, N*, main figure
python scripts/analysis/a2_shortcuts.py   # RQ2: baseline table, shortcut-solvable vs shortcut-fails curves and t50
python scripts/analysis/a3_late.py        # RQ3: trend over the last five checkpoints
python scripts/analysis/a4_errors.py      # error types and distance to the supporting facts
```

Tables go to `outputs/tables/` (csv) and figures to `outputs/figures/` (png + pdf). The default metric is greedy
exact match; `--metric rank` uses candidate-ranking accuracy instead.

### If time runs short

Add `--reduced` to every `run_grid.py` call: 9 checkpoints, 2 seeds and 3 learning rates (about 100 runs in total).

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
tmux new -s pde                             # keeps running if the browser tab closes (detach: Ctrl-b d)
bash scripts/run_all.sh --until lr          # LR selection: 9 checkpoints x {1e-5, 3e-5, 1e-4} at N=256 (27 runs)
bash scripts/run_all.sh --from e2           # E2 main grid (72 runs) + E3 (4 runs); can run on another person's GPU
```

`run_all.sh` runs 3 training processes per GPU and chains the stages so the GPU never sits idle. If the session ends
early, open a new one and run `bash scripts/run_all.sh` again: finished runs are skipped.
Batch jobs are also possible: `scripts/slurm/run.sbatch` and `scripts/slurm/submit.sh`.

## Shared training settings (`src/pde/config.py`)

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.01, gradient clipping 1.0, full fine-tuning |
| Batch | 32, as 4 micro-batches of 8 (gradient accumulation keeps memory at ~8 GB per process, so 3 processes fit on one A100 40 GB) |
| Learning rate | linear warm-up for 50 steps, then constant; value from E1 |
| Early stopping | evaluate on dev (150 questions per task, shared by all runs) every 50 steps; stop after 6 evaluations without improvement, but never before 5 epochs without improvement (so slow learners such as step0 at N=1024 are not cut off on a plateau); at least 200 and at most 3000 steps; keep the best dev step |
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
