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
LRS = (1e-5, 3e-5, 1e-4)                  # pilot: 1e-4 fails at step143000, 3e-5 best
LR_SELECT_N = 256                          # N used to pick the learning rate per checkpoint
E1A_CHECKPOINTS = (0, 4000, 143000)        # early / middle / late
E1A_N = (16, 256, 1024)
E3_CHECKPOINTS = (0, 143000)
E3_N = 1024
LR_TOLERANCE = 0.01                        # E1a: "insensitive to N" if within 1 point of dev accuracy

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
MAX_STEPS = 3000

# GPU card assignment: each card gets early, middle and late checkpoints
CARDS = {
    1: (0, 2000, 64000),
    2: (256, 4000, 100000),
    3: (1000, 16000, 143000),
}


def revision(step: int) -> str:
    return f"step{step}"


def tokens_seen(step: int) -> int:
    return step * TOKENS_PER_STEP
