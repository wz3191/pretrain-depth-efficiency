"""One SFT run (guide section 7.0): fine-tune one Pythia checkpoint on N examples per task, early-stop on dev,
then write per-question test predictions.

    python -m pde.train --ckpt 4000 --N 256 --seed 0 --lr 1e-4            # variant "full"
    python -m pde.train --ckpt 143000 --N 1024 --seed 0 --lr 1e-4 --variant noq   # E3

Outputs (outputs/runs/):
    {variant}_step{ckpt}_N{N}_s{seed}_lr{lr}.jsonl       one line per test question
    {variant}_step{ckpt}_N{N}_s{seed}_lr{lr}.meta.json   best_step, dev_acc, timings, settings
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config
from .babi import Example, answer_vocabulary, dev_subset, load_all, sample_train
from .evaluate import amp_dtype, predict
from .formatting import encode_train


def run_name(variant: str, ckpt: int, n: int, seed: int, lr: float) -> str:
    return f"{variant}_step{ckpt}_N{n}_s{seed}_lr{lr:g}"


@dataclass
class Data:
    train_pool: dict[int, list[Example]]
    dev: list[Example]
    test: list[Example]
    candidates: list[str]


def load_data(data_dir: Path = config.DATA_DIR) -> Data:
    train = load_all("train", data_dir=data_dir)
    valid = load_all("valid", data_dir=data_dir)
    test = load_all("test", data_dir=data_dir)
    dev = [ex for t in config.TASKS for ex in dev_subset(valid[t])]
    test_all = [ex for t in config.TASKS for ex in test[t]]
    return Data(train, dev, test_all, answer_vocabulary(train))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(model_name: str, ckpt: int | None, device):
    kw = {"revision": config.revision(ckpt)} if ckpt is not None else {}
    tok = AutoTokenizer.from_pretrained(model_name, **kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, **kw).to(device)
    return tok, model


def _batches(encoded, batch_size: int, gen: torch.Generator):
    """Endless stream of shuffled batches; reshuffles every epoch with a seed-controlled generator."""
    while True:
        order = torch.randperm(len(encoded), generator=gen).tolist()
        for i in range(0, len(order) - batch_size + 1 if len(order) >= batch_size else 1, batch_size):
            yield [encoded[j] for j in order[i:i + batch_size]]


def _collate(batch, pad_id: int, device):
    L = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, e in enumerate(batch):
        n = len(e.input_ids)
        ids[i, :n] = torch.tensor(e.input_ids)
        labels[i, :n] = torch.tensor(e.labels)
        mask[i, :n] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def accuracy(preds: list[dict], examples: list[Example], key: str) -> float:
    return float(np.mean([p[key] == ex.answer for p, ex in zip(preds, examples)]))


def run_one(ckpt: int | None, n: int, seed: int, lr: float, data: Data, *, variant: str = "full",
            model_name: str = config.MODEL_NAME, out_dir: Path = config.RUNS_DIR, max_len: int = 2048,
            batch_size: int = config.BATCH_SIZE, micro_batch: int = 8, max_steps: int = config.MAX_STEPS,
            min_steps: int = config.MIN_STEPS, eval_every: int = config.EVAL_EVERY,
            patience: int = config.PATIENCE, eval_batch: int = 32, device: str | None = None,
            tag_ckpt: int | None = None, overwrite: bool = False) -> dict:
    """Train, early-stop on dev ranking accuracy, evaluate on test, save results. Returns the meta dict."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    name = run_name(variant, ckpt if tag_ckpt is None else tag_ckpt, n, seed, lr)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path, pred_path = out_dir / f"{name}.meta.json", out_dir / f"{name}.jsonl"
    if meta_path.exists() and pred_path.exists() and not overwrite:
        return json.loads(meta_path.read_text())

    t0 = time.time()
    set_seed(seed)
    tok, model = load_model(model_name, ckpt, device)
    train = [ex for t in config.TASKS for ex in sample_train(data.train_pool[t], n, seed)]
    encoded = [encode_train(ex, tok, max_len, variant) for ex in train]
    n_trunc = sum(e.dropped_sentences > 0 for e in encoded)
    n_support_lost = sum(e.support_dropped for e in encoded)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / config.WARMUP_STEPS))
    gen = torch.Generator().manual_seed(seed)
    stream = _batches(encoded, min(batch_size, len(encoded)), gen)
    pad_id = tok.pad_token_id
    dt = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)   # loss scaling only needed for fp16
    accum = max(1, math.ceil(min(batch_size, len(encoded)) / micro_batch))
    # patience in evaluations: at least `patience`, and at least PATIENCE_EPOCHS epochs of training data,
    # so slow learners (e.g. the randomly initialised step0 with N=1024) are not stopped on a temporary plateau
    steps_per_epoch = max(1, len(encoded) // min(batch_size, len(encoded)))
    patience = max(patience, math.ceil(config.PATIENCE_EPOCHS * steps_per_epoch / eval_every))

    best = {"dev_acc": -1.0, "step": 0}
    best_state = None
    bad_evals = 0
    history = []
    step = 0
    while step < max_steps:
        model.train()
        batch = next(stream)
        opt.zero_grad(set_to_none=True)
        chunk = math.ceil(len(batch) / accum)
        loss_total = 0.0
        n_tok_total = sum(sum(l != -100 for l in e.labels) for e in batch)
        for i in range(0, len(batch), chunk):
            ids, labels, mask = _collate(batch[i:i + chunk], pad_id, device)
            target = labels[:, 1:]
            sel = target != -100
            with torch.autocast("cuda", dtype=dt or torch.bfloat16, enabled=dt is not None):
                hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
                # logits only where there is a target token (answer + eos), not over the whole sequence
                logits = model.get_output_embeddings()(hidden[:, :-1][sel])
            # token-level mean over the whole batch (not per micro-batch)
            loss = torch.nn.functional.cross_entropy(logits.float(), target[sel], reduction="sum") / n_tok_total
            scaler.scale(loss).backward()
            loss_total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % eval_every == 0 or step == max_steps:
            dev_preds = predict(model, tok, data.dev, data.candidates, max_len, variant, eval_batch, generate=False)
            dev_acc = accuracy(dev_preds, data.dev, "pred_rank")
            history.append({"step": step, "train_loss": loss_total, "dev_acc": dev_acc})
            print(f"  [{name}] step {step}  loss {loss_total:.3f}  dev {dev_acc:.3f}", flush=True)
            if dev_acc > best["dev_acc"]:
                best = {"dev_acc": dev_acc, "step": step}
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
            if step >= min_steps and bad_evals >= patience:
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    t1 = time.time()
    preds = predict(model, tok, data.test, data.candidates, max_len, variant, eval_batch, generate=True)
    with open(pred_path, "w") as f:
        for ex, p in zip(data.test, preds):
            f.write(json.dumps({"ckpt": ckpt if tag_ckpt is None else tag_ckpt, "N": n, "seed": seed, "lr": lr,
                                "variant": variant, "task": ex.task, "qid": ex.qid, "gold": ex.answer,
                                "pred_gen": p["pred_gen"], "pred_rank": p["pred_rank"]}) + "\n")
    test_acc = {f"task{t}_{k}": float(np.mean([p[f"pred_{k}"] == ex.answer for ex, p in zip(data.test, preds)
                                               if ex.task == t]))
                for t in config.TASKS for k in ("gen", "rank")}
    meta = {"name": name, "ckpt": ckpt if tag_ckpt is None else tag_ckpt, "N": n, "seed": seed, "lr": lr,
            "variant": variant, "model": model_name, "best_step": best["step"], "dev_acc": best["dev_acc"],
            "stopped_step": step, "test_acc": test_acc, "train_seconds": round(train_time, 1),
            "eval_seconds": round(time.time() - t1, 1), "n_train": len(train), "n_truncated": n_trunc,
            "n_support_lost": n_support_lost, "max_len": max_len, "patience_evals": patience, "max_steps": max_steps, "min_steps": min_steps,
            "eval_every": eval_every, "micro_batch": micro_batch, "history": history,
            "device": str(device), "amp_dtype": str(dt)}
    meta_path.write_text(json.dumps(meta, indent=1))
    del model, best_state, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--variant", choices=["full", "noq"], default="full")
    ap.add_argument("--model", default=config.MODEL_NAME)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.RUNS_DIR)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--min-steps", type=int, default=config.MIN_STEPS,
                    help="diagnostics: set --min-steps = --max-steps to train without early stopping")
    ap.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    meta = run_one(a.ckpt, a.N, a.seed, a.lr, load_data(a.data_dir), variant=a.variant, model_name=a.model,
                   out_dir=a.out_dir, max_len=a.max_len, micro_batch=a.micro_batch, overwrite=a.overwrite,
                   min_steps=a.min_steps, max_steps=a.max_steps)
    print(json.dumps({k: meta[k] for k in ("name", "best_step", "dev_acc", "test_acc", "train_seconds")}, indent=1))


if __name__ == "__main__":
    main()
