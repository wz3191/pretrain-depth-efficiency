"""A1 (RQ1): when does each capability become cheap to learn?

Outputs
  tables/a1_accuracy.csv     accuracy per (ckpt, N, seed, task)
  tables/a1_t50.csv          t50 per task (log10 tokens and tokens) with 95% bootstrap CI + logistic midpoint
  tables/a1_delta.csv        differences of log10 t50 between tasks with 95% CI (H1 test)
  tables/a1_nstar.csv        N* per (ckpt, task)
  figures/a1_learning_curves, figures/a1_main_gain, figures/a1_t50

    python scripts/analysis/a1_timing.py [--metric gen|rank] [--boot 1000]
"""
import argparse

import numpy as np
import pandas as pd
from common import (INK, MUTED, TASK_COLORS, TASK_NAMES, correctness_array, load_predictions, plt, save,
                    save_table, style, token_axis)

from pde import config
from pde.metrics import aulc, ci, log_tokens, logistic_midpoint, n_star, normalized_gain, t50_log10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["gen", "rank"], default="gen")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    df = load_predictions("full")
    ns = np.array(config.N_VALUES)
    arrays, ckpts = {}, None
    for t in config.TASKS:
        arrays[t], ck = correctness_array(df, t, a.metric, ckpts=sorted(df.ckpt.unique()))
        ckpts = ck
    ckpts = np.array(ckpts)
    if ckpts[0] != 0:
        raise SystemExit("step0 is required as the no-pretraining reference")
    x = log_tokens(ckpts)

    # accuracy table
    rows = []
    for t, arr in arrays.items():
        acc = np.nanmean(arr, axis=3)  # [ckpt, N, seed]
        for i, c in enumerate(ckpts):
            for j, n in enumerate(ns):
                for k in range(acc.shape[2]):
                    rows.append({"task": t, "ckpt": int(c), "N": int(n), "seed": k, "acc": acc[i, j, k]})
    save_table(pd.DataFrame(rows), "a1_accuracy")

    # point estimates
    mean_acc = {t: np.nanmean(arr, axis=(2, 3)) for t, arr in arrays.items()}       # [ckpt, N]
    au = {t: aulc(ns, mean_acc[t]) for t in config.TASKS}                             # [ckpt]
    G = {t: normalized_gain(au[t]) for t in config.TASKS}
    t50 = {t: t50_log10(ckpts, au[t]) for t in config.TASKS}

    # joint bootstrap: the same resampled seeds for all tasks, questions resampled within each task
    rng = np.random.default_rng(0)
    n_seed = next(iter(arrays.values())).shape[2]
    boot = {t: np.empty(a.boot) for t in config.TASKS}
    for b in range(a.boot):
        s = rng.integers(0, n_seed, n_seed)
        for t, arr in arrays.items():
            q = rng.integers(0, arr.shape[3], arr.shape[3])
            acc_b = np.nanmean(arr[:, :, s][:, :, :, q], axis=(2, 3))
            boot[t][b] = t50_log10(ckpts, aulc(ns, acc_b))

    t50_rows = []
    for t in config.TASKS:
        lo, hi = ci(boot[t])
        t50_rows.append({"task": t, "t50_log10_tokens": t50[t], "ci_low": lo, "ci_high": hi,
                         "t50_tokens_B": 10 ** t50[t] / 1e9 if not np.isnan(t50[t]) else np.nan,
                         "logistic_mid_log10": logistic_midpoint(ckpts, au[t]),
                         "boot_nan_share": float(np.isnan(boot[t]).mean())})
    save_table(pd.DataFrame(t50_rows), "a1_t50")
    delta_rows = []
    for t1, t2 in ((1, 2), (1, 3), (2, 3)):
        d = boot[t2] - boot[t1]
        lo, hi = ci(d)
        delta_rows.append({"comparison": f"log10 t50(task{t2}) - log10 t50(task{t1})",
                           "estimate": t50[t2] - t50[t1], "ci_low": lo, "ci_high": hi,
                           "excludes_zero": bool(lo > 0 or hi < 0)})
    dtab = pd.DataFrame(delta_rows)
    save_table(dtab, "a1_delta")
    print(pd.DataFrame(t50_rows).round(3).to_string(index=False))
    print(dtab.round(3).to_string(index=False))

    # N*
    nrows = []
    for t in config.TASKS:
        target = 0.9 * mean_acc[t][-1, -1]
        for i, c in enumerate(ckpts):
            nrows.append({"task": t, "ckpt": int(c), "target_acc": target, "N_star": n_star(ns, mean_acc[t][i], target)})
    save_table(pd.DataFrame(nrows), "a1_nstar")

    # figure 1: learning curves
    show = [c for c in (0, 1000, 4000, 16000, 143000) if c in ckpts]
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(show)))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, t in zip(axs, config.TASKS):
        for c, col in zip(show, shades):
            i = list(ckpts).index(c)
            acc = np.nanmean(arrays[t][i], axis=2)            # [N, seed]
            m, sd = acc.mean(1), acc.std(1)
            ax.errorbar(np.log10(ns), m, yerr=sd, color=col, lw=2, marker="o", ms=4, capsize=2, label=f"step{c}")
        ax.set_xticks(np.log10(ns), [str(n) for n in ns])
        ax.set_xlabel("SFT examples per task (log scale)", fontsize=9, color=MUTED)
        ax.set_title(TASK_NAMES[t], fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.02)
        style(ax)
    axs[0].set_ylabel("test accuracy", fontsize=9, color=MUTED)
    axs[-1].legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, "a1_learning_curves")

    # figure 2: main figure, normalised gain vs pretraining tokens with t50
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for t in config.TASKS:
        ax.plot(x, G[t], color=TASK_COLORS[t], lw=2, marker="o", ms=4, label=TASK_NAMES[t])
        if not np.isnan(t50[t]):
            lo, hi = ci(boot[t])
            ax.errorbar([t50[t]], [0.5], xerr=[[t50[t] - lo], [hi - t50[t]]], color=TASK_COLORS[t],
                        marker="D", ms=8, mec="white", capsize=3, zorder=5)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    token_axis(ax, x[0])
    ax.set_ylabel("normalised gain G(t)", fontsize=9, color=MUTED)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax)
    save(fig, "a1_main_gain")

    # figure 3: t50 per task with CI
    fig, ax = plt.subplots(figsize=(5, 3))
    for k, t in enumerate(config.TASKS):
        if np.isnan(t50[t]):
            continue
        lo, hi = ci(boot[t])
        ax.errorbar([t50[t]], [k], xerr=[[t50[t] - lo], [hi - t50[t]]], color=TASK_COLORS[t], marker="D",
                    ms=8, capsize=3)
    ax.set_yticks(range(3), [TASK_NAMES[t] for t in config.TASKS])
    ax.invert_yaxis()
    token_axis(ax, x[0])
    ax.set_title("t50 (95% bootstrap CI)", fontsize=10, color=INK, loc="left")
    style(ax)
    save(fig, "a1_t50")


if __name__ == "__main__":
    main()
