"""Experiment constants shared by every script (see the action guide, sections 4-7)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# both can be overridden with environment variables (used by the tests)
DATA_DIR = Path(os.environ.get("PDE_DATA_DIR", ROOT / "data" / "babi"))   # qa1_train.txt, qa1_valid.txt, ...
RESULTS_DIR = Path(os.environ.get("PDE_RESULTS_DIR", ROOT / "outputs"))
RUNS_DIR = RESULTS_DIR / "runs"            # one jsonl + one meta.json per SFT run
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LR_TABLE = RESULTS_DIR / "lr_table.json"

MODEL_NAME = "EleutherAI/pythia-160m-deduped"
TOKENS_PER_STEP = 2_097_152                # Pythia: 1024 sequences x 2048 tokens per step

TASKS = (1, 2, 3)

# 9 checkpoints (reduced from 15 after the pilot measured ~25 min per N=1024 run on an A100):
# dense early (abrupt early changes), x4 spacing in the middle, 3 points at the end (RQ3)
CHECKPOINTS = (0, 256, 1000, 2000, 4000, 16000, 64000, 100000, 143000)
LATE_CHECKPOINTS = (64000, 100000, 143000)
FULL_CHECKPOINTS = (0, 64, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000,
                    64000, 80000, 100000, 120000, 143000)       # original plan, kept for reference
REDUCED_CHECKPOINTS = (0, 1000, 4000, 16000, 64000, 143000)    # emergency fallback

N_VALUES = (16, 64, 256, 1024)             # SFT examples per task, x4 spacing
SEEDS = (0, 1, 2)
# Learning rate: every (checkpoint, N) cell picks its own best LR on dev (seed 0) from the same candidates.
LRS = (1e-5, 3e-5, 1e-4)                  # pilot: 1e-4 fails at step143000, 3e-5 best there
# If a cell's best LR is the smallest or largest one tried, the next value on this ladder is added for that cell
# (repeated until the best LR is inside the tried range, or the ladder ends), so no cell is limited by the grid edge.
LR_LADDER = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
E3_CHECKPOINTS = (0, 143000)
E3_N = 1024

DEV_PER_TASK = 150
DEV_SEED = 1234

# Shared SFT settings (guide section 7.0)
BATCH_SIZE = 32
WARMUP_STEPS = 50
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
# Fixed training budget, no early stopping: every run trains for TRAIN_STEPS steps, is evaluated on dev every
# EVAL_EVERY steps, and the step with the best dev accuracy is the one evaluated on test.
# (Early stopping was dropped after the pilot: during the long initial plateau of small-N and step0 runs, dev
# accuracy does not move, so a patience rule stopped runs before they had started to learn.)
TRAIN_STEPS = 3000
EVAL_EVERY = 100
MIN_STEPS = TRAIN_STEPS                    # min = max: training never stops early
MAX_STEPS = TRAIN_STEPS
PATIENCE = 6                               # unused while MIN_STEPS == MAX_STEPS (kept for the train.py CLI)
PATIENCE_EPOCHS = 5
# A run whose best dev step falls in the last 20% of its budget may still be improving: it is re-run with twice the
# steps (same rule for every cell), up to MAX_TRAIN_STEPS.
EXTEND_IF_BEST_AFTER = 0.8
MAX_TRAIN_STEPS = 12000

# Partitions a Slurm job may start on (whichever has a free GPU first): A100 only. run_all.sh picks 3 processes
# on a 40 GB GPU (and would pick 2 on a 24 GB one).
SLURM_PARTITIONS = "c12m85-a100-1,c24m170-a100-2"


def revision(step: int) -> str:
    return f"step{step}"


def tokens_seen(step: int) -> int:
    return step * TOKENS_PER_STEP
