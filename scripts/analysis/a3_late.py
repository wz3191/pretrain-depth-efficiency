"""A3 (RQ3): does sample efficiency keep improving at the end of pretraining?

Uses only the last three checkpoints (config.LATE_CHECKPOINTS: 64k, 100k, 143k), per task:
  1. which checkpoint has the highest AULC (peak),
  2. AULC(peak) - AULC(143000) with a 95% bootstrap CI (seeds and questions resampled jointly),
  3. least-squares slope of AULC on log10(tokens) over these points, with a 95% bootstrap CI.
"Overtraining signal" = peak before 143000, difference CI above 0, slope CI below 0.

Outputs: tables/a3_late.csv, tables/a3_late_aulc.csv, figures/a3_late

    python scripts/analysis/a3_late.py [--metric gen|rank] [--boot 1000]
"""
import argparse

import numpy as np
import pandas as pd
from common import (INK, MUTED, TASK_COLORS, TASK_NAMES, correctness_array, load_predictions, plt, save,
                    save_table, style)

from pde import config
from pde.metrics import aulc, ci, log_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["gen", "rank"], default="gen")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    df = load_predictions("full")
    late = [c for c in config.LATE_CHECKPOINTS if c in set(df.ckpt)]
    if len(late) < 3:
        raise SystemExit(f"need at least 3 late checkpoints, have {late}")
    ns = np.array(config.N_VALUES)
    x = log_tokens(late)
    rng = np.random.default_rng(0)
    rows, aulc_rows = [], []
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for t in config.TASKS:
        arr, _ = correctness_array(df, t, a.metric, ckpts=late)          # [ckpt, N, seed, q]
        per_seed = aulc(ns, np.nanmean(arr, axis=3).transpose(0, 2, 1))  # [ckpt, seed]
        mean = np.nanmean(per_seed, axis=1)
        sd = np.nanstd(per_seed, axis=1)
        peak = int(np.nanargmax(mean))
        diff = mean[peak] - mean[-1]
        slope = np.polyfit(x, mean, 1)[0]
        n_seed, n_q = arr.shape[2], arr.shape[3]
        bd, bs = np.empty(a.boot), np.empty(a.boot)
        for b in range(a.boot):
            s = rng.integers(0, n_seed, n_seed)
            q = rng.integers(0, n_q, n_q)
            m = aulc(ns, np.nanmean(arr[:, :, s][:, :, :, q], axis=(2, 3)))
            bd[b] = m[peak] - m[-1]        # peak fixed at the point estimate
            bs[b] = np.polyfit(x, m, 1)[0]
        dlo, dhi = ci(bd)
        slo, shi = ci(bs)
        rows.append({"task": t, "peak_ckpt": late[peak], "aulc_peak_minus_final": diff, "diff_ci_low": dlo,
                     "diff_ci_high": dhi, "slope_per_decade": slope, "slope_ci_low": slo, "slope_ci_high": shi,
                     "overtraining_signal": bool(late[peak] != late[-1] and dlo > 0 and shi < 0)})
        for c, m_, s_ in zip(late, mean, sd):
            aulc_rows.append({"task": t, "ckpt": c, "aulc_mean": m_, "aulc_sd": s_})
        ax.errorbar(range(len(late)), mean, yerr=sd, color=TASK_COLORS[t], lw=2, marker="o", ms=5, capsize=3,
                    label=TASK_NAMES[t])
    ax.set_xticks(range(len(late)), [f"{c // 1000}k" for c in late])
    ax.set_xlabel("checkpoint (step)", fontsize=9, color=MUTED)
    ax.set_ylabel("AULC (error bar = sd over seeds)", fontsize=9, color=MUTED)
    ax.set_title("Late pretraining checkpoints", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    save(fig, "a3_late")
    tab = pd.DataFrame(rows)
    save_table(tab, "a3_late")
    save_table(pd.DataFrame(aulc_rows), "a3_late_aulc")
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
