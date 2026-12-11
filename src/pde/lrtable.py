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
