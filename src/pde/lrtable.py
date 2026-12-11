"""Learning-rate table written by scripts/experiments/select_lr.py and read by run_grid.py and the analyses.

Format: {"lr": {"<ckpt>": {"<N>": lr}}, "lr_noq": {...same for E3...}, "pending": [...], "capped": [...]}. Only cells whose choice is final
(best LR strictly inside the tried range, or at the end of config.LR_LADDER) are in "lr".
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config


def load(path: Path = config.LR_TABLE) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def lr_for(table: dict | None, ckpt: int, n: int, variant: str = "full") -> float | None:
    """Final learning rate of the (checkpoint, N) cell, or None if it is not chosen yet."""
    if table is None:
        return None
    key = "lr" if variant == "full" else f"lr_{variant}"
    return table.get(key, {}).get(str(ckpt), {}).get(str(n))


def fixed_budget(meta: dict) -> bool:
    """Run made with the current rules: fixed budget (no early stopping), at least TRAIN_STEPS steps."""
    return meta.get("min_steps") == meta.get("max_steps") and (meta.get("max_steps") or 0) >= config.TRAIN_STEPS


def needs_more_steps(meta: dict) -> bool:
    """Best dev step in the last 20% of the budget and the budget can still be doubled."""
    return (meta["best_step"] > config.EXTEND_IF_BEST_AFTER * meta["max_steps"]
            and 2 * meta["max_steps"] <= config.MAX_TRAIN_STEPS)


def finished(meta: dict) -> bool:
    return fixed_budget(meta) and not needs_more_steps(meta)
