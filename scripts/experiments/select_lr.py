"""E1: pick learning rates from finished sweeps (seed 0, variant full) and write outputs/lr_table.json.

Rule (guide E1a): for each E1a checkpoint, take the LR chosen at N=256. If, at N=16 and N=1024, that LR's dev
accuracy is within LR_TOLERANCE (1 point) of the best LR at that N, the choice is "insensitive to N" and every
checkpoint uses one LR picked at N=256 (mode per_ckpt). Otherwise mode per_ckpt_N: run
`run_grid.py --exp e1b --all-n` and E2 uses the best LR per (checkpoint, N).

    python scripts/experiments/select_lr.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from pde import config  # noqa: E402


def main():
    rows = []
    for p in config.RUNS_DIR.glob("full_*_s0_*.meta.json"):
        m = json.loads(p.read_text())
        rows.append({"ckpt": m["ckpt"], "N": m["N"], "lr": m["lr"], "dev_acc": m["dev_acc"]})
    if not rows:
        sys.exit("no seed-0 runs found in outputs/runs")
    df = pd.DataFrame(rows)
    # keep only (ckpt, N) cells that were swept (>= 3 learning rates); E2 seed-0 runs use one LR and are skipped
    full = df.groupby(["ckpt", "N"]).filter(lambda g: g["lr"].nunique() >= 3)

    best = full.loc[full.groupby(["ckpt", "N"])["dev_acc"].idxmax()]
    per_ckpt_n = defaultdict(dict)
    for r in best.itertuples():
        per_ckpt_n[str(int(r.ckpt))][str(int(r.N))] = float(r.lr)
    per_ckpt = {c: v[str(config.LR_SELECT_N)] for c, v in per_ckpt_n.items() if str(config.LR_SELECT_N) in v}

    report, sensitive = [], False
    for c in config.E1A_CHECKPOINTS:
        if str(c) not in per_ckpt:
            continue
        chosen = per_ckpt[str(c)]
        for n in config.E1A_N:
            g = full[(full.ckpt == c) & (full.N == n)]
            if g.empty:
                continue
            best_acc = g.dev_acc.max()
            chosen_acc = g[g.lr == chosen].dev_acc.max()
            gap = float(best_acc - chosen_acc)
            flag = bool(gap > config.LR_TOLERANCE)
            sensitive |= flag
            report.append({"ckpt": c, "N": n, "lr@256": chosen, "best_lr": per_ckpt_n[str(c)][str(n)],
                           "dev_gap": round(gap, 4), "sensitive": flag})
    mode = "per_ckpt_N" if sensitive else "per_ckpt"
    table = {"mode": mode, "per_ckpt": per_ckpt, "per_ckpt_N": per_ckpt_n, "e1a_report": report}
    config.LR_TABLE.parent.mkdir(parents=True, exist_ok=True)
    config.LR_TABLE.write_text(json.dumps(table, indent=1))

    print("E1a check:")
    print(pd.DataFrame(report).to_string(index=False) if report else "  (E1a runs not finished yet)")
    print(f"\nmode = {mode}")
    if sensitive:
        print("Best LR depends on N -> run: python scripts/experiments/run_grid.py --exp e1b --all-n --card K")
    print("\nLR per checkpoint (chosen at N=256):")
    for c in config.CHECKPOINTS:
        print(f"  step{c:<7d} {per_ckpt.get(str(c), '-')}")
    print(f"\nwrote {config.LR_TABLE}")
    tab = config.TABLES_DIR / "lr_sweep.csv"
    tab.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["ckpt", "N", "lr"]).to_csv(tab, index=False)


if __name__ == "__main__":
    main()
