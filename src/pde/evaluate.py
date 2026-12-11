"""Evaluation: candidate ranking (dev, fast) and greedy generation exact match (test, primary metric).

Batches are left-padded; position ids are computed from the attention mask so padding does not shift
rotary positions. Generation is greedy (deterministic): at most `max_new_tokens` tokens, stopping at <eos>
or a newline; the first word of the output is compared with the gold answer.
"""
from __future__ import annotations

import re

import torch

from .babi import Example
from .formatting import encode_prompt


def amp_dtype(device) -> torch.dtype | None:
    """bf16 on GPUs that support it (A100, L4, A10, H100), fp16 otherwise (T4, V100); None on CPU."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def candidate_token_ids(tok, candidates: list[str]) -> list[int]:
    ids = []
    for c in candidates:
        t = tok(" " + c, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"candidate {c!r} is {len(t)} tokens; ranking assumes single-token answers")
        ids.append(t[0])
    return ids


def _left_pad(seqs: list[list[int]], pad_id: int, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    return ids.to(device), mask.to(device)


def _forward_last(model, ids, mask):
    """Logits at the last position only (avoids materialising [batch, length, vocab])."""
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    h = model.base_model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
    return model.get_output_embeddings()(h).float()


_NEWLINE_CACHE: dict[int, set[int]] = {}


def _newline_ids(tok) -> set[int]:
    key = id(tok)
    if key not in _NEWLINE_CACHE:
        _NEWLINE_CACHE[key] = {i for i in range(len(tok)) if "\n" in tok.decode([i])}
    return _NEWLINE_CACHE[key]


def _first_word(text: str) -> str | None:
    m = re.match(r"\s*([A-Za-z]+)", text)
    return m.group(1).lower() if m else None


@torch.no_grad()
def predict(model, tok, examples: list[Example], candidates: list[str], max_len: int,
            variant: str = "full", batch_size: int = 64, generate: bool = True,
            max_new_tokens: int = 3) -> list[dict]:
    """Return one dict per example: {pred_rank, pred_gen (None if generate=False)}."""
    model.eval()
    device = next(model.parameters()).device
    cand_ids = torch.tensor(candidate_token_ids(tok, candidates), device=device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop = (_newline_ids(tok) | {tok.eos_token_id}) if generate else set()
    results = []
    dt = amp_dtype(device)
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts = [encode_prompt(ex, tok, max_len - max_new_tokens, variant)[0] for ex in batch]
        ids, mask = _left_pad(prompts, pad_id, device)
        with torch.autocast("cuda", dtype=dt or torch.bfloat16, enabled=dt is not None):
            logits = _forward_last(model, ids, mask)
        rank = [candidates[j] for j in logits[:, cand_ids].argmax(-1).tolist()]
        gens = [None] * len(batch)
        if generate:
            generated = [[] for _ in batch]
            done = [False] * len(batch)
            nxt = logits.argmax(-1)
            for step in range(max_new_tokens):
                for i, t in enumerate(nxt.tolist()):
                    if done[i]:
                        continue
                    if t in stop:
                        done[i] = True
                    else:
                        generated[i].append(t)
                if all(done) or step == max_new_tokens - 1:
                    break
                ids = torch.cat([ids, nxt[:, None]], dim=1)
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                with torch.autocast("cuda", dtype=dt or torch.bfloat16, enabled=dt is not None):
                    nxt = _forward_last(model, ids, mask).argmax(-1)
            gens = [_first_word(tok.decode(g)) for g in generated]
        results.extend({"pred_rank": r, "pred_gen": g} for r, g in zip(rank, gens))
    return results
