"""A4 (supports RQ2): which kinds of errors disappear with more pretraining, and does accuracy depend on how far
back the supporting facts are?

Error categories are defined in src/pde/errors.py (assigned with the state tracker).
Distance = number of story sentences between the question and the earliest supporting fact.

Outputs
  tables/a4_error_types.csv   share of all test questions per (task, ckpt, N, category), averaged over seeds
  tables/a4_distance.csv      accuracy per (task, ckpt, N, distance bucket)
  figures/a4_error_types (N=1024), figures/a4_distance (N=1024)

    python scripts/analysis/a4_errors.py [--metric gen|rank]
"""
import argparse

import numpy as np
import pandas as pd
from common import INK, MUTED, TASK_NAMES, load_predictions, load_test_labels, plt, save, save_table, style

from pde import config
from pde.babi import answer_vocabulary, load_all
from pde.errors import CATEGORIES, classify

BUCKETS = [(1, 3, "1-3"), (4, 8, "4-8"), (9, 10 ** 6, ">=9")]
CAT_COLORS = ["#f47230", "#f2a600", "#257de0", "#8e6bd8", "#00b894", "#9c9c9c"]


def bucket(d: int) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= d <= hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["gen", "rank"], default="gen")
    a = ap.parse_args()
    pred_col = f"pred_{a.metric}"

    test = {ex.qid: ex for exs in load_all("test").values() for ex in exs}
    locations = set(answer_vocabulary(load_all("train")))
    df = load_predictions("full")
    df["error_type"] = [classify(test[q], p if isinstance(p, str) else None, locations)
                        for q, p in zip(df.qid, df[pred_col])]
    labels = load_test_labels().set_index("qid")
    df["bucket"] = df.qid.map(labels["distance"]).map(bucket)

    # error-type shares (denominator = all questions of the task, so the bars stack to the error rate)
    rows = []
    for (t, c, n, s), g in df.groupby(["task", "ckpt", "N", "seed"]):
        counts = g.error_type.value_counts()
        for cat in CATEGORIES[t]:
            rows.append({"task": t, "ckpt": c, "N": n, "seed": s, "category": cat, "share": counts.get(cat, 0) / len(g)})
    err = pd.DataFrame(rows).groupby(["task", "ckpt", "N", "category"], as_index=False)["share"].mean()
    save_table(err, "a4_error_types")

    dist = (df.groupby(["task", "ckpt", "N", "seed", "bucket"])[f"correct_{a.metric}"].mean()
            .groupby(["task", "ckpt", "N", "bucket"]).agg(["mean", "std"]).reset_index())
    counts = labels.assign(bucket=labels.distance.map(bucket)).groupby(["task", "bucket"]).size().rename("n_questions")
    dist = dist.merge(counts.reset_index(), on=["task", "bucket"])
    save_table(dist, "a4_distance")

    n_max = max(config.N_VALUES)
    ckpts = sorted(df.ckpt.unique())
    show = [c for c in (0, 1000, 4000, 16000, 64000, 143000) if c in ckpts]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, t in zip(axs, config.TASKS):
        bottom = np.zeros(len(show))
        for cat, col in zip(CATEGORIES[t], CAT_COLORS):
            v = np.array([err[(err.task == t) & (err.ckpt == c) & (err.N == n_max) & (err.category == cat)]
                          .share.sum() for c in show])
            ax.bar(range(len(show)), v, bottom=bottom, color=col, width=0.62, edgecolor="white", lw=1.5, label=cat)
            bottom += v
        ax.set_xticks(range(len(show)), [str(c) for c in show])
        ax.set_xlabel("checkpoint (step)", fontsize=9, color=MUTED)
        ax.set_title(f"{TASK_NAMES[t]}, N={n_max}", fontsize=10, color=INK, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        style(ax)
    axs[0].set_ylabel("share of test questions (stacks to error rate)", fontsize=9, color=MUTED)
    save(fig, "a4_error_types")

    picks = [c for c in (0, 4000, 143000) if c in ckpts]
    shades = plt.cm.Blues(np.linspace(0.4, 0.95, len(picks)))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    w = 0.8 / max(1, len(picks))
    for ax, t in zip(axs, config.TASKS):
        for k, (c, col) in enumerate(zip(picks, shades)):
            d = dist[(dist.task == t) & (dist.ckpt == c) & (dist.N == n_max)].set_index("bucket")
            vals = [d["mean"].get(b, np.nan) for _, _, b in BUCKETS]
            ax.bar(np.arange(len(BUCKETS)) + (k - (len(picks) - 1) / 2) * w, vals, width=w * 0.9, color=col,
                   label=f"step{c}")
        ax.set_xticks(range(len(BUCKETS)), [b for _, _, b in BUCKETS])
        ax.set_xlabel("sentences between question and earliest supporting fact", fontsize=9, color=MUTED)
        ax.set_title(f"{TASK_NAMES[t]}, N={n_max}", fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        style(ax)
    axs[0].set_ylabel("test accuracy", fontsize=9, color=MUTED)
    save(fig, "a4_distance")


if __name__ == "__main__":
    main()
