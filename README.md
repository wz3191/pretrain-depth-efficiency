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
  config.py               all constants: checkpoints, N values, seeds, learning rates, training settings, Slurm partition
  babi.py                 bAbI parsing, nested per-seed sampling, fixed dev subset
  tracker.py              rule-based world-state tracker (not a model): who is where, who holds what, object paths
  shortcuts.py            shortcut rules S1/S2/S3 and the "shortcut-solvable" test labels
  errors.py               error-type classification (A4)
  formatting.py           prompt format, answer-only loss labels, sentence-level truncation of long stories
  evaluate.py             dev: candidate ranking accuracy; test: greedy generation exact match (+ ranking)
  train.py                one SFT run (fixed step budget, best dev step kept); writes per-question predictions
  metrics.py              AULC, normalised gain G(t), t50, N*, bootstrap, logistic midpoint
  lrtable.py              learning-rate table I/O
scripts/
  data/                   download_babi.sh, prepare_babi.py, download_checkpoints.py, check_data.py   (E0)
  experiments/            run_grid.py (E0-E3 training jobs), select_lr.py (E1)
  analysis/               a1_timing.py, a2_shortcuts.py, a3_late.py, a4_errors.py (A1-A4), e2_tables.py   (CPU only)
  slurm/                  env.sh, run.sbatch, submit.sh   (NYU HPC environment / batch jobs)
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
| E0 | data check, pilot, learning-rate diagnostics, step0 no-early-stopping diagnostic (`outputs/diag_long/`) | done |
| E1 | LR sweep: every (checkpoint, N) x {1e-5, 3e-5, 1e-4}, seed 0; same sweep for the E3 baseline; extra LRs for cells whose best LR is at the edge | 149 (done) |
| E2 | seeds 1 and 2 at each cell's chosen LR (seed 0 is the E1 run at that LR) | 72 (done) |
| E3 | question removed (Kaushik & Lipton, 2018), step0 / step143000, N=1024, seeds 1 and 2 | 4 (done) |

All 225 runs are in `outputs/runs/`; summaries in `outputs/lr_table.json` and `outputs/tables/` (see `outputs/README.md`,
including a note on ten step143000 runs that were executed twice).

**Training budget.** Every run trains for a fixed 3000 steps (no early stopping), is evaluated on dev every 100
steps, and the step with the best dev accuracy is evaluated on test (model selection on dev within a fixed budget,
cf. Dodge et al., 2020). If the best step falls in the last 20% of the budget, the run is repeated with twice the
steps (up to 12000), by the same rule for every cell. Early stopping was dropped after the pilot: small-N and step0
runs sit on a long initial plateau where dev accuracy does not move, and a patience rule stopped them before they
had started to learn. Runs made under the old rule are not part of the repository.

**Learning-rate rule.** Each cell takes the LR with the best dev accuracy (seed 0); every cell gets the same three
candidates (per-checkpoint tuning as in Springer et al., 2025, here also per N). If the best LR is the smallest or
largest one tried, the next value on the ladder 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 is added for that cell and
the choice repeats, so no cell is limited by the edge of the grid. Ties go to the smaller LR.

**Slurm jobs.** `scripts/slurm/submit.sh` splits each stage into independent jobs that may start on any free
A100 (3 processes per GPU); all jobs write to the same `outputs/runs/`.

```bash
python scripts/data/download_checkpoints.py      # once, on a node with internet: all 9 checkpoints into HF_HOME
bash scripts/slurm/submit.sh e1                  # E1: 10 jobs (one per checkpoint, 12 sweep runs each,
                                                 #     + 1 job for the E3 sweep)
squeue -u $USER                                  # logs: logs/<job name>_<job id>.out and logs/ckpt_*/
pde_run python scripts/experiments/select_lr.py  # when every E1 job is done: the full learning-rate table
git add outputs/lr_table.json outputs/tables/lr_sweep.csv && git commit -m "Learning-rate table" && git push

# E2 + E3 (seeds 1 and 2), e.g. on a teammate's account after git pull:
bash scripts/slurm/submit.sh e2                  # 9 jobs, one per checkpoint; fails if the LR table is incomplete
# step143000 uses small learning rates and long runs: if its job hits the 6-hour limit, resubmit it
# (sbatch -J e2_c143000 -p c12m85-a100-1 scripts/slurm/run.sbatch --from e2 --ckpt 143000); finished runs are skipped
```

Re-submitting a job is safe once the previous one has left `squeue`: finished runs are skipped. Runs made on
different accounts are combined by committing `outputs/runs/` (file names never clash).

### A1-A4: analyses (CPU)

```bash
python scripts/analysis/a1_timing.py      # RQ1: t50 with CIs, differences between tasks, N*, main figure
python scripts/analysis/a2_shortcuts.py   # RQ2: baseline table, shortcut-solvable vs shortcut-fails curves and t50
python scripts/analysis/a3_late.py        # RQ3: trend over the last three checkpoints (64k, 100k, 143k)
python scripts/analysis/a4_errors.py      # error types and distance to the supporting facts
python scripts/analysis/e2_tables.py     # E2/E3 summary tables (per run and per cell, three-seed means)
```

Tables go to `outputs/tables/` (csv) and figures to `outputs/figures/` (png + pdf). The default metric is greedy
exact match; `--metric rank` uses candidate-ranking accuracy instead.

### If time runs short

`--reduced` (run_all.sh or run_grid.py) keeps 6 of the 9 checkpoints.

## Running on NYU HPC Cloud Bursting

Course account `ds_ga_1011-2026fa`, 300 GPU hours per student. The environment and data check are done once in an
Open OnDemand session; the experiments were run as Slurm batch jobs (`scripts/slurm/submit.sh`, partition
`c12m85-a100-1`), which keep running when the session closes. A CPU session (partition `n2c48m24`, 0 GPUs) is enough
to submit and monitor jobs. An interactive GPU instance whose GPU stays idle for ~20 minutes is shut down
automatically.

Session form: Number of GPUs `1` (or `0` for a CPU session), Slurm Account `ds_ga_1011-2026fa`, Slurm Partition
`c12m85-a100-1`, root directory `home`.

In a terminal inside the session:

```bash
git clone https://github.com/wz3191/pretrain-depth-efficiency && cd pretrain-depth-efficiency
bash scripts/setup_env.sh                   # ~10 min: Python 3.11 + PyTorch + requirements in ~/miniforge3 (env "pde")
source scripts/slurm/env.sh                 # every new terminal: activates the env
pde_run python -m pytest -q                 # ~1 minute
pde_run python scripts/data/check_data.py   # tracker 100% OK, answers single-token
# then the submit.sh commands of "Running the experiments"
```

Each Slurm job runs `scripts/run_all.sh` for its checkpoints (3 training processes per A100). `run_all.sh` can also be
started directly inside an interactive GPU session (with nohup; there is no tmux on the nodes).

## Shared training settings (`src/pde/config.py`)

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.01, gradient clipping 1.0, full fine-tuning |
| Batch | 32, as 4 micro-batches of 8 (gradient accumulation keeps memory at ~8 GB per process: 3 processes on an A100 40 GB, 2 on an L4 24 GB) |
| Learning rate | linear warm-up for 50 steps, then constant; value chosen per (checkpoint, N) in E1 |
| Training budget | 3000 steps for every run, no early stopping; dev (150 questions per task, shared by all runs) every 100 steps; the best dev step is evaluated on test; a run whose best step is in the last 20% is repeated with 2x steps (up to 12000) |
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
2. Per-question predictions of every run (E1, E2, E3) are committed in `outputs/runs/` (one `.jsonl` + `.meta.json`
   per run). Run the four analysis scripts to regenerate every table and figure.

## References

- Biderman et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. ICML.
- Weston et al. (2015). Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks.
- Springer et al. (2025). Overtrained Language Models Are Harder to Fine-Tune. ICML.
- Sun & Dredze (2025). Amuro & Char: Analyzing the Relationship between Pre-Training and Fine-Tuning of LLMs. RepL4NLP.
- Kaushik & Lipton (2018). How Much Reading Does Reading Comprehension Require? EMNLP.
- Dodge et al. (2020). Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping.
