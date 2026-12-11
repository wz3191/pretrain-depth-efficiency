"""A2 (RQ2): is the late progress real multi-step reasoning or a shortcut?

Uses the test-set labels from scripts/data/check_data.py (rules S1-S3, "shortcut_solvable") and splits the SAME E2
predictions into two groups of questions.

Outputs
  tables/a2_baselines.csv   per task: accuracy of each rule, of E3 (question removed), of step0 / final at N=1024,
                            and the share of shortcut-solvable questions
  tables/a2_groups.csv      accuracy per (task, ckpt, N, group), mean and sd over seeds
  tables/a2_t50.csv         t50 per (task, group) with 95% bootstrap CI
  figures/a2_groups

    python scripts/analysis/a2_shortcuts.py [--metric gen|rank] [--boot 1000]
"""
import argparse

import numpy as np
import pandas as pd
from common import (INK, MUTED, TASK_NAMES, correctness_array, load_predictions, load_test_labels, plt, save,
                    save_table, style, token_axis)

from pde import config
from pde.metrics import aulc, bootstrap, ci, log_tokens, t50_log10

GROUPS = {True: "shortcut-solvable", False: "shortcut-fails"}
GROUP_COLORS = {True: "#257de0", False: "#f47230"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["gen", "rank"], default="gen")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    labels = load_test_labels()
    df = load_predictions("full")
    ckpts = sorted(df.ckpt.unique())
    ns = np.array(config.N_VALUES)
    x = log_tokens(ckpts)
    final, n_max = max(ckpts), int(ns[-1])

    # baselines table
    try:
        noq = load_predictions("noq")
    except SystemExit:
        noq = None
    rows = []
    for t in config.TASKS:
        lab = labels[labels.task == t]
        row = {"task": t, "n_test": len(lab), "share_shortcut_solvable": lab.shortcut_solvable.mean()}
        for c in [c for c in lab.columns if c.startswith("correct_")]:
            row[f"rule_{c.split('_', 1)[1]}_acc"] = lab[c].mean()
        for c in (0, final):
            d = df[(df.task == t) & (df.ckpt == c) & (df.N == n_max)]
            accs = d.groupby("seed")[f"correct_{a.metric}"].mean()
            row[f"step{c}_N{n_max}_acc"] = accs.mean()
            row[f"step{c}_N{n_max}_sd"] = accs.std()
            if noq is not None:
                e = noq[(noq.task == t) & (noq.ckpt == c)].groupby("seed")[f"correct_{a.metric}"].mean()
                row[f"E3_noq_step{c}_acc"] = e.mean() if len(e) else np.nan
        rows.append(row)
    base = pd.DataFrame(rows)
    save_table(base, "a2_baselines")
    print(base.round(3).T.to_string())

    # grouped accuracy + t50 per group
    grows, trows = [], []
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, t in zip(axs, config.TASKS):
        lab = labels[labels.task == t].set_index("qid")
        for g in (True, False):
            qids = sorted(lab.index[lab.shortcut_solvable == g])
            if len(qids) < 10:
                print(f"  task {t}: only {len(qids)} questions in group {GROUPS[g]}; skipped")
                continue
            arr, _ = correctness_array(df, t, a.metric, ckpts=ckpts, qids=qids)
            acc = np.nanmean(arr, axis=3)          # [ckpt, N, seed]
            for i, c in enumerate(ckpts):
                for j, n in enumerate(ns):
                    grows.append({"task": t, "group": GROUPS[g], "ckpt": int(c), "N": int(n),
                                  "acc_mean": np.nanmean(acc[i, j]), "acc_sd": np.nanstd(acc[i, j]),
                                  "n_questions": len(qids)})
            est = t50_log10(ckpts, aulc(ns, np.nanmean(arr, axis=(2, 3))))
            lo, hi = ci(bootstrap(lambda m: t50_log10(ckpts, aulc(ns, m)), arr, a.boot))
            trows.append({"task": t, "group": GROUPS[g], "t50_log10_tokens": est, "ci_low": lo, "ci_high": hi,
                          "n_questions": len(qids)})
            m = acc[:, -1].mean(1)
            ax.plot(x, m, color=GROUP_COLORS[g], lw=2, marker="o", ms=4, label=f"{GROUPS[g]} (n={len(qids)})")
            ax.fill_between(x, acc[:, -1].min(1), acc[:, -1].max(1), color=GROUP_COLORS[g], alpha=0.15)
        ax.axhline(1 / 6, color=MUTED, lw=0.8, ls=":")
        token_axis(ax, x[0])
        ax.set_title(f"{TASK_NAMES[t]}, N={n_max}", fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        style(ax)
    axs[0].set_ylabel("test accuracy (band = min-max over seeds)", fontsize=9, color=MUTED)
    save(fig, "a2_groups")
    save_table(pd.DataFrame(grows), "a2_groups")
    t50tab = pd.DataFrame(trows)
    save_table(t50tab, "a2_t50")
    print(t50tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
