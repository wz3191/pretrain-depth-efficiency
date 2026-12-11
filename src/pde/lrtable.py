"""Learning-rate table written by scripts/experiments/select_lr.py and read by scripts/experiments/run_grid.py."""
from __future__ import annotations

import json
from pathlib import Path

from . import config


def load(path: Path = config.LR_TABLE) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def lr_for(table: dict, ckpt: int, n: int) -> float | None:
    """Per-checkpoint LR (chosen at N=256), unless E1a found sensitivity to N (mode per_ckpt_N)."""
    if table is None:
        return None
    by_n = table.get("per_ckpt_N", {}).get(str(ckpt), {})
    if table.get("mode") == "per_ckpt_N":
        return by_n.get(str(n))
    return table.get("per_ckpt", {}).get(str(ckpt))


def best_at(table: dict, ckpt: int, n: int) -> float | None:
    """Best LR measured at exactly (ckpt, N), if that sweep exists (used by E3 at N=1024)."""
    if table is None:
        return None
    return table.get("per_ckpt_N", {}).get(str(ckpt), {}).get(str(n))
