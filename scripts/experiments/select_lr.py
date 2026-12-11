"""Pick the learning rate of every (checkpoint, N) cell from its seed-0 runs and write outputs/lr_table.json.

Rule: each cell uses the LR with the best dev accuracy (seed 0, full prompt). Every cell gets the same candidates
(config.LRS). If the best LR is the smallest or the largest one tried, the choice is not final: the next value on
config.LR_LADDER is added for that cell ("pending", run by `run_grid.py --exp lr`), until the best LR lies inside the
tried range or the ladder ends. Ties go to the smaller LR. Runs that hit MAX_STEPS are listed as "capped".
The question-removed baseline (E3, variant noq) is tuned the same way, so it is not handicapped by a borrowed LR.

    python scripts/experiments/select_lr.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pandas as pd  # noqa: E402

from pde import config  # noqa: E402

LADDER = list(config.LR_LADDER)


def next_lr(tried: list[float], best: float) -> float | None:
    """The LR to add if `best` is at the edge of `tried`; None if the choice is final."""
    lo, hi = min(tried), max(tried)
    i = min(range(len(LADDER)), key=lambda k: abs(LADDER[k] - best))
    if len(tried) > 1 and lo < best < hi:
        return None
    if best == hi and i + 1 < len(LADDER) and LADDER[i + 1] not in tried:
        return LADDER[i + 1]
    if best == lo and i > 0 and LADDER[i - 1] not in tried:
        return LADDER[i - 1]
    return None


def main():
    rows = []
    for p in [*config.RUNS_DIR.glob("full_*_s0_*.meta.json"), *config.RUNS_DIR.glob("noq_*_s0_*.meta.json")]:
        m = json.loads(p.read_text())
        rows.append({"variant": p.name.split("_")[0], "ckpt": m["ckpt"], "N": m["N"], "lr": float(m["lr"]), "dev_acc": m["dev_acc"],
                     "best_step": m.get("best_step"), "stopped_step": m.get("stopped_step"),
                     "max_steps": m.get("max_steps", 3000),          # runs made before max_steps was stored: 3000
                     **{f"test_t{t}": m.get("test_acc", {}).get(f"task{t}_gen") for t in config.TASKS}})
    if not rows:
        sys.exit("no seed-0 runs found in outputs/runs")
    df = pd.DataFrame(rows).sort_values(["variant", "ckpt", "N", "lr"]).reset_index(drop=True)

    lr, lr_noq, pending, incomplete = {}, {}, [], []
    for (v, c, n), g in df.groupby(["variant", "ckpt", "N"]):
        out = lr if v == "full" else lr_noq
        tried = sorted(g.lr.unique())
        missing = [x for x in config.LRS if not any(abs(x - t) < 1e-12 for t in tried)]
        if missing:
            incomplete.append({"variant": v, "ckpt": int(c), "N": int(n), "missing_lrs": missing})
            continue
        best = float(g.loc[g.dev_acc.idxmax(), "lr"])        # rows sorted by lr: ties go to the smaller LR
        nxt = next_lr(tried, best)
        if nxt is None:
            out.setdefault(str(int(c)), {})[str(int(n))] = best
        else:
            pending.append({"variant": v, "ckpt": int(c), "N": int(n), "best_lr": best, "add_lr": nxt})
    capped = df[df.stopped_step.fillna(0) >= df.max_steps][["variant", "ckpt", "N", "lr"]].to_dict("records")

    table = {"lr": lr, "lr_noq": lr_noq, "pending": pending, "incomplete": incomplete, "capped": capped}
    config.LR_TABLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.LR_TABLE.with_suffix(f".tmp{os.getpid()}")       # atomic: several sessions may share the folder
    tmp.write_text(json.dumps(table, indent=1))
    os.replace(tmp, config.LR_TABLE)

    grid = pd.DataFrame([{"ckpt": int(c), **{f"N={n}": f"{v[str(n)]:g}" if str(n) in v else "-" for n in config.N_VALUES}}
                         for c, v in sorted(lr.items(), key=lambda kv: int(kv[0]))])
    print("chosen LR per (checkpoint, N):")
    print(grid.to_string(index=False) if len(grid) else "  (none final yet)")
    if lr_noq:
        print("E3 (question removed), chosen LR:", {f"step{c} N={n}": f"{x:g}" for c, by in lr_noq.items()
                                                   for n, x in by.items()})
    if pending:
        print(f"\n{len(pending)} cell(s) with the best LR at the edge of the tried range -> extra LR to run:")
        print(pd.DataFrame(pending).to_string(index=False))
    if incomplete:
        print(f"\n{len(incomplete)} cell(s) still missing some of the base LRs {config.LRS}")
    if capped:
        print(f"\nWARNING: {len(capped)} run(s) stopped at their step limit, not by early stopping:", capped)
    print(f"\nwrote {config.LR_TABLE}")
    tab = config.TABLES_DIR / "lr_sweep.csv"
    tab.parent.mkdir(parents=True, exist_ok=True)
    tmp = tab.with_suffix(f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, tab)


if __name__ == "__main__":
    main()
