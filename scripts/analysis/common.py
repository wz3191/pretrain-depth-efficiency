"""Shared loading and plotting helpers for the analyses A1-A4 (CPU only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pde import config, lrtable  # noqa: E402

TASK_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
TASK_NAMES = {1: "Task 1 (1 fact)", 2: "Task 2 (2 facts)", 3: "Task 3 (3 facts)"}
INK, MUTED, GRID = "#333333", "#888888", "#e6e6e6"


def load_predictions(variant: str = "full", runs_dir: Path = config.RUNS_DIR,
                     selected_lr_only: bool = True) -> pd.DataFrame:
    """All per-question predictions, keeping only runs at each cell's selected learning rate
    (the LR sweeps leave runs at other learning rates in the same folder)."""
    files = []
    for f in sorted(runs_dir.glob(f"{variant}_*.jsonl")):          # only runs finished under the current rules
        meta = f.with_suffix(".meta.json")
        if meta.exists() and lrtable.finished(json.loads(meta.read_text())):
            files.append(f)
    if not files:
        raise SystemExit(f"no {variant} runs in {runs_dir}")
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    if selected_lr_only:
        table = lrtable.load()
        if table is None:
            raise SystemExit("outputs/lr_table.json missing: run scripts/experiments/select_lr.py first")
        cells = df[["ckpt", "N"]].drop_duplicates()
        cells["lr_sel"] = [lrtable.lr_for(table, int(c), int(n), variant) for c, n in zip(cells.ckpt, cells.N)]
        df = df.merge(cells, on=["ckpt", "N"])
        df = df[np.isclose(df.lr, df.lr_sel.astype(float).fillna(-1))].drop(columns="lr_sel")
    df["correct_gen"] = df.pred_gen == df.gold
    df["correct_rank"] = df.pred_rank == df.gold
    return df


def correctness_array(df: pd.DataFrame, task: int, metric: str = "gen", ckpts=None, ns=None, seeds=None,
                      qids=None) -> tuple[np.ndarray, list[int]]:
    """float array [ckpt, N, seed, question] (nan where a run is missing) and the checkpoint list used."""
    d = df[df.task == task]
    ckpts = sorted(d.ckpt.unique()) if ckpts is None else list(ckpts)
    ns = list(config.N_VALUES) if ns is None else list(ns)
    seeds = sorted(d.seed.unique()) if seeds is None else list(seeds)
    qids = sorted(d.qid.unique()) if qids is None else list(qids)
    ci = {c: i for i, c in enumerate(ckpts)}
    ni = {n: i for i, n in enumerate(ns)}
    si = {s: i for i, s in enumerate(seeds)}
    qi = {q: i for i, q in enumerate(qids)}
    arr = np.full((len(ckpts), len(ns), len(seeds), len(qids)), np.nan)
    d = d[d.ckpt.isin(ci) & d.N.isin(ni) & d.seed.isin(si) & d.qid.isin(qi)]
    arr[d.ckpt.map(ci).values, d.N.map(ni).values, d.seed.map(si).values, d.qid.map(qi).values] = \
        d[f"correct_{metric}"].astype(float).values
    missing = np.isnan(arr).all(axis=3)
    if missing.any():
        idx = np.argwhere(missing)
        print(f"  warning: task {task}: {len(idx)} (ckpt, N, seed) runs missing, e.g. "
              f"step{ckpts[idx[0][0]]} N={ns[idx[0][1]]} seed={seeds[idx[0][2]]}")
    return arr, ckpts


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def token_axis(ax, x_step0: float):
    ticks = [t for t in (9, 10, 11) if t > x_step0]
    ax.set_xticks([x_step0] + ticks, ["0\n(step0)"] + [f"{10 ** (t - 9):g}B" for t in ticks])
    ax.set_xlabel("pretraining tokens (log scale)", fontsize=9, color=MUTED)


def save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}.png/.pdf")


def save_table(df: pd.DataFrame, name: str):
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / f"{name}.csv", index=False)
    print(f"  saved tables/{name}.csv")


def load_test_labels() -> pd.DataFrame:
    p = config.TABLES_DIR / "test_labels.csv"
    if not p.exists():
        raise SystemExit("outputs/tables/test_labels.csv missing: run scripts/data/check_data.py first")
    return pd.read_csv(p)


def write_json(obj, name: str):
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLES_DIR / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
