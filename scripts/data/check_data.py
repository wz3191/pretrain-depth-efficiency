"""E0 data checks. Run once after downloading bAbI (CPU only, a minute or two).

  1. parsing: example counts per task and split
  2. state tracker: its answers must match the official answers on 100% of questions (unit test on real data)
  3. answer vocabulary, and that every answer is ONE token for the Pythia tokenizer (needed for ranking)
  4. token-length distribution of prompts (to pick --max-len)
  5. shortcut labels for the test set -> outputs/tables/test_labels.csv (used by A2 / A4), plus the rule table

    python scripts/data/check_data.py [--no-tokenizer]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pde import config  # noqa: E402
from pde.babi import answer_vocabulary, load_all  # noqa: E402
from pde.formatting import prompt_text  # noqa: E402
from pde.shortcuts import label  # noqa: E402
from pde.tracker import UnknownSentence, answer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tokenizer", action="store_true", help="skip checks that need the Pythia tokenizer")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    a = ap.parse_args()

    splits = {s: load_all(s, data_dir=a.data_dir) for s in ("train", "valid", "test")}
    print("== 1. counts (questions)")
    print(pd.DataFrame({s: {f"task{t}": len(v[t]) for t in config.TASKS} for s, v in splits.items()}))

    print("\n== 2. state tracker vs official answers")
    ok = True
    for s, by_task in splits.items():
        for t, exs in by_task.items():
            wrong, unknown = [], Counter()
            for ex in exs:
                try:
                    if answer(ex.story, ex.question) != ex.answer:
                        wrong.append(ex)
                except UnknownSentence as e:
                    unknown[str(e)] += 1
            status = "OK" if not wrong and not unknown else "MISMATCH"
            ok &= status == "OK"
            print(f"{s:5s} task{t}: {len(exs) - len(wrong) - sum(unknown.values())}/{len(exs)} {status}")
            for sent, c in unknown.most_common(5):
                print(f"    unparsed sentence ({c}x): {sent!r}")
            for ex in wrong[:3]:
                print(f"    {ex.qid}: gold={ex.answer} tracker={answer(ex.story, ex.question)} q={ex.question!r}")
    if not ok:
        print("!! fix src/pde/tracker.py before running anything else (shortcuts and error types depend on it)")

    vocab = answer_vocabulary(splits["train"])
    print(f"\n== 3. answer vocabulary ({len(vocab)}): {vocab}")
    if not a.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        lens = {w: len(tok(" " + w, add_special_tokens=False)["input_ids"]) for w in vocab}
        bad = {w: n for w, n in lens.items() if n != 1}
        print("all single-token" if not bad else f"!! multi-token answers: {bad}")

        print("\n== 4. prompt length in tokens (full variant)")
        for t in config.TASKS:
            n = np.array([len(tok(prompt_text(ex.story, ex.question), add_special_tokens=False)["input_ids"])
                          for ex in splits["train"][t]])
            print(f"task{t}: mean {n.mean():.0f}  p50 {np.median(n):.0f}  p95 {np.percentile(n, 95):.0f}  max {n.max()}")

    print("\n== 5. shortcut labels on the test set")
    rows = [label(ex) for t in config.TASKS for ex in splits["test"][t]]
    df = pd.DataFrame(rows)
    out = config.TABLES_DIR / "test_labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summary = df.groupby("task").agg(
        **{c: (c, "mean") for c in df.columns if c.startswith("correct_")},
        shortcut_solvable=("shortcut_solvable", "mean"), n=("qid", "count"))
    print(summary.round(3))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
