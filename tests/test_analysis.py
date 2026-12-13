"""Run check_data.py, select_lr.py and the four analyses on simulated predictions (CPU)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pde import config  # noqa: E402
from pde.babi import load_all  # noqa: E402
from synth import make_dataset  # noqa: E402

PLACES = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def _fake_runs(data_dir: Path, runs: Path):
    """Simulated predictions: accuracy rises with log tokens, later for harder tasks (H1-like)."""
    rng = np.random.default_rng(0)
    test = [e for exs in load_all("test", data_dir=data_dir).values() for e in exs]
    x = {c: np.log10(max(c, 6.4) * config.TOKENS_PER_STEP) for c in config.CHECKPOINTS}
    runs.mkdir(parents=True)

    def write(variant, c, n, s, lr, p_fn):
        name = f"{variant}_step{c}_N{n}_s{s}_lr{lr:g}"
        with open(runs / f"{name}.jsonl", "w") as f:
            for e in test:
                ok = rng.random() < p_fn(e.task)
                pred = e.answer if ok else rng.choice([p for p in PLACES if p != e.answer])
                f.write(json.dumps({"ckpt": c, "N": n, "seed": s, "lr": lr, "variant": variant, "task": e.task,
                                    "qid": e.qid, "gold": e.answer, "pred_gen": pred, "pred_rank": pred}) + "\n")
        acc = {f"task{k}_{w}": round(float(p_fn(k)), 3) for k in config.TASKS for w in ("gen", "rank")}
        (runs / f"{name}.meta.json").write_text(json.dumps({"ckpt": c, "N": n, "seed": s, "lr": lr, "variant": variant,
                                                             "dev_acc": 0.9 if lr == 3e-5 else 0.2,
                                                             "best_step": 1000, "min_steps": 3000,
                                                             "max_steps": 3000, "n_support_lost": 0,
                                                             "test_acc": acc}))

    for c in config.CHECKPOINTS:
        for n in config.N_VALUES:
            for s in config.SEEDS:
                def p(t, c=c, n=n):
                    mid = {1: 9.3, 2: 10.1, 3: 10.9}[t]
                    g = 1 / (1 + np.exp(-(x[c] - mid) / 0.3)) if c else 0.0
                    return 0.17 + 0.75 * g * (0.4 + 0.6 * np.log(n) / np.log(1024))
                write("full", c, n, s, 3e-5, p)
            for lr in config.LRS:                  # rest of the seed-0 LR sweep, worse on dev
                if lr != 3e-5:
                    write("full", c, n, 0, lr, lambda t: 0.2)
    for c in config.E3_CHECKPOINTS:
        for s in config.SEEDS:
            write("noq", c, config.E3_N, s, 3e-5, lambda t: 0.3)
        for lr in config.LRS:
            if lr != 3e-5:
                write("noq", c, config.E3_N, 0, lr, lambda t: 0.2)


def test_analysis_scripts(tmp_path):
    data_dir = make_dataset(tmp_path / "babi")
    res = tmp_path / "outputs"
    _fake_runs(data_dir, res / "runs")
    env = {**os.environ, "PDE_DATA_DIR": str(data_dir), "PDE_RESULTS_DIR": str(res), "MPLBACKEND": "Agg"}
    for cmd in (["scripts/data/check_data.py", "--no-tokenizer"], ["scripts/experiments/select_lr.py"],
                ["scripts/analysis/a1_timing.py", "--boot", "30"], ["scripts/analysis/a2_shortcuts.py", "--boot", "30"],
                ["scripts/analysis/a3_late.py", "--boot", "30"], ["scripts/analysis/a4_errors.py"],
                ["scripts/analysis/e2_tables.py"]):
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{cmd}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
        assert "missing" not in r.stdout, r.stdout[-2000:]
    lr = json.loads((res / "lr_table.json").read_text())
    assert not lr["pending"] and not lr["incomplete"]                              # fake data: 3e-5 best
    assert {v for by_n in lr["lr"].values() for v in by_n.values()} == {3e-5}
    assert len(lr["lr"]) == len(config.CHECKPOINTS) and all(len(v) == len(config.N_VALUES) for v in lr["lr"].values())
    for f in ("a1_t50", "a1_delta", "a1_nstar", "a2_baselines", "a2_groups", "a3_late", "a4_error_types",
              "a4_distance", "test_labels", "e2-runs", "e2-cells", "e3-runs", "e3-cells"):
        assert (res / "tables" / f"{f}.csv").exists(), f
    for f in ("a1_learning_curves", "a1_main_gain", "a1_t50", "a2_groups", "a3_late", "a4_error_types",
              "a4_distance"):
        assert (res / "figures" / f"{f}.png").exists(), f
    import csv
    assert len(list(csv.DictReader(open(res / "tables" / "e2-runs.csv")))) == len(config.CHECKPOINTS) * len(config.N_VALUES) * 2
    assert len(list(csv.DictReader(open(res / "tables" / "e3-cells.csv")))) == len(config.E3_CHECKPOINTS)
