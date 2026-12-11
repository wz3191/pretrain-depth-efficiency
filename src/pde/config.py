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
EVAL_EVERY = 50
PATIENCE = 6                               # evaluations without improvement ...
PATIENCE_EPOCHS = 5                        # ... but never less than 5 epochs (matters for large N, e.g. step0 at N=1024)
MIN_STEPS = 200
MAX_STEPS = 5000                           # runs stop by early stopping well before this; a run that
                                           # reaches it is reported by select_lr.py (not converged)

# Splitting the work across machines by checkpoint (each machine runs its checkpoints end to end:
# LR sweep -> per-cell choice -> seeds 1-2 -> E3 for its E3 checkpoints). Each part mixes early, middle and late.
PARTS = {
    2: {1: (0, 1000, 4000, 64000, 143000), 2: (256, 2000, 16000, 100000)},
    3: {1: (0, 4000, 143000), 2: (256, 16000, 100000), 3: (1000, 2000, 64000)},
}


def revision(step: int) -> str:
    return f"step{step}"


def tokens_seen(step: int) -> int:
    return step * TOKENS_PER_STEP
