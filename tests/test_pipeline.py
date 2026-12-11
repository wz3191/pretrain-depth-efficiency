"""End-to-end smoke test on CPU: a tiny random GPT-NeoX model + a word-level tokenizer stand in for Pythia.
Checks label masking, left-padding invariance of evaluation, one full SFT run, and the job lists."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pde import config  # noqa: E402
from pde.babi import load_all  # noqa: E402
from pde.evaluate import _forward_last, _left_pad, predict  # noqa: E402
from pde.formatting import encode_prompt, encode_train, prompt_text  # noqa: E402
from pde.train import load_data, run_one  # noqa: E402
from synth import make_dataset  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("tiny")
    data_dir = make_dataset(root / "babi")
    words = set()
    for split in ("train", "valid", "test"):
        for exs in load_all(split, data_dir=data_dir).values():
            for e in exs:
                for text in [prompt_text(e.story, e.question), e.answer]:
                    words.update(w for w, _ in pre_tokenizers.Whitespace().pre_tokenize_str(text))
    vocab = {"<eos>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(sorted(words))}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>")
    cfg = GPTNeoXConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=128, max_position_embeddings=512, eos_token_id=0, pad_token_id=0)
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(cfg)
    model_dir = root / "model"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    return data_dir, model_dir, tok, model


def test_label_mask(tiny):
    data_dir, _, tok, _ = tiny
    e = load_all("train", data_dir=data_dir)[2][0]
    enc = encode_train(e, tok, 512)
    target = [i for i in enc.labels if i != -100]
    assert tok.decode(target[:-1]).strip() == e.answer and target[-1] == tok.eos_token_id
    assert enc.labels[:enc.prompt_len] == [-100] * enc.prompt_len


def test_truncation_keeps_question(tiny):
    data_dir, _, tok, _ = tiny
    e = max(load_all("train", data_dir=data_dir)[1], key=lambda x: len(x.story))
    ids, dropped = encode_prompt(e, tok, max_len=40)
    assert dropped > 0 and len(ids) <= 40
    assert tok.convert_ids_to_tokens(ids[-2:]) == ["Answer", ":"]
    assert e.question.split()[0] in tok.convert_ids_to_tokens(ids)
    noq, _ = encode_prompt(e, tok, max_len=512, variant="noq")
    assert "Question" not in tok.decode(noq)


def test_left_padding_invariance(tiny):
    """Padding a short prompt on the left must not change its last-position logits (position ids from the mask)."""
    data_dir, _, tok, model = tiny
    exs = load_all("test", data_dir=data_dir)[1][:2]
    p = [encode_prompt(e, tok, 512)[0] for e in exs]
    model.eval()
    with torch.no_grad():
        alone = [_forward_last(model, *_left_pad([s], 0, "cpu")) for s in p]
        batch = _forward_last(model, *_left_pad(p, 0, "cpu"))
    for i in range(2):
        assert torch.allclose(alone[i][0], batch[i], atol=1e-4)


def test_predict_outputs(tiny):
    data_dir, _, tok, model = tiny
    exs = load_all("test", data_dir=data_dir)[3][:5]
    out = predict(model, tok, exs, ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"], 512)
    assert len(out) == 5 and all(o["pred_rank"] in {"bathroom", "bedroom", "garden", "hallway", "kitchen", "office"}
                                 for o in out)


def test_run_one_end_to_end(tiny, tmp_path):
    data_dir, model_dir, _, _ = tiny
    data = load_data(data_dir)
    meta = run_one(None, 16, 0, 1e-3, data, model_name=str(model_dir), out_dir=tmp_path, max_len=512,
                   max_steps=40, min_steps=20, eval_every=10, patience=2, tag_ckpt=0, device="cpu")
    for k in ("best_step", "dev_acc", "test_acc", "history"):
        assert k in meta
    lines = (tmp_path / f"{meta['name']}.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(data.test)
    row = json.loads(lines[0])
    assert {"ckpt", "N", "seed", "lr", "task", "qid", "gold", "pred_gen", "pred_rank"} <= set(row)
    # a second call is skipped (results already exist)
    assert run_one(None, 16, 0, 1e-3, data, model_name=str(model_dir), out_dir=tmp_path, tag_ckpt=0,
                   device="cpu")["name"] == meta["name"]
    noq = run_one(None, 16, 0, 1e-3, data, variant="noq", model_name=str(model_dir), out_dir=tmp_path,
                  max_len=512, max_steps=20, min_steps=10, eval_every=10, patience=1, tag_ckpt=0, device="cpu")
    assert noq["name"].startswith("noq_")


def test_job_counts(tmp_path, monkeypatch):
    import run_grid
    from pde import lrtable
    lr = {str(c): {str(n): 3e-5 for n in config.N_VALUES} for c in config.CHECKPOINTS}
    del lr["0"]["16"]                                                       # a cell that is not final yet
    table = {"lr": lr, "lr_noq": {"0": {"1024": 1e-4}, "143000": {"1024": 3e-5}},
             "pending": [{"variant": "full", "ckpt": 0, "N": 16, "best_lr": 1e-4, "add_lr": 3e-4}], "incomplete": []}
    monkeypatch.setattr(lrtable, "load", lambda *a, **k: table)
    assert len(run_grid.jobs_for("lr", False)[0]) == 108 + 6 + 1            # 9 ckpts x 4 N x 3 LRs + E3 sweep + 1 extra
    jobs, missing = run_grid.jobs_for("e2", False)
    assert len(jobs) == 35 * 2 and missing == ["step0 N=16"]                # seeds 1-2 per final cell
    assert {j[3] for j in jobs} == {1, 2}                                   # seed 0 is the E1 sweep run
    assert len(run_grid.jobs_for("e3", False)[0]) == 4                      # 2 ckpts x seeds 1-2
    # one Slurm job per cell: (step0, N=1024) also gets the E3 sweep and E3 seeds
    assert len(run_grid.jobs_for("lr", False, [0], [1024])[0]) == 3 + 3
    assert len(run_grid.jobs_for("lr", False, [0], [16])[0]) == 3 + 1      # + the pending extra LR of that cell
    assert len(run_grid.jobs_for("e3", False, [0], [64])[0]) == 0
    assert len(run_grid.jobs_for("e3", False, [143000], [1024])[0]) == 2
    cells = [(c, n) for c in config.CHECKPOINTS for n in config.N_VALUES]
    assert sum(len(run_grid.jobs_for("lr", False, [c], [n])[0]) for c, n in cells) == 108 + 6 + 1


def test_run_status():
    from pde import lrtable
    base = {"min_steps": 3000, "max_steps": 3000, "best_step": 1500}
    assert lrtable.finished(base)
    assert not lrtable.finished({**base, "best_step": 2500})                 # best in the last 20%: extend
    assert lrtable.finished({**base, "best_step": 11000, "min_steps": 12000, "max_steps": 12000})  # at the cap
    assert not lrtable.finished({"min_steps": 200, "max_steps": 5000, "best_step": 300})  # old early-stopping run


def test_next_lr():
    from select_lr import next_lr
    assert next_lr([1e-5, 3e-5, 1e-4], 3e-5) is None                         # inside: final
    assert next_lr([1e-5, 3e-5, 1e-4], 1e-4) == 3e-4                         # top edge: go up
    assert next_lr([1e-5, 3e-5, 1e-4], 1e-5) == 3e-6                         # bottom edge: go down
    assert next_lr([1e-5, 3e-5, 1e-4, 3e-4], 1e-4) is None                   # now inside
    assert next_lr([1e-5, 3e-5, 1e-4, 3e-4, 1e-3], 1e-3) is None             # end of ladder: final
