"""Turn examples into token ids.

Prompt (variant "full"):            Prompt (variant "noq", E3: question removed):
    <story sentence 1>                  <story sentence 1>
    ...                                 ...
    Question: Where is Mary?            Answer:
    Answer:
Target: " bathroom" + <eos>. Loss is computed on the target only (prompt labels = -100).
If a prompt is too long, whole sentences are dropped from the start of the story (the question is always kept).
"""
from __future__ import annotations

from dataclasses import dataclass

from .babi import Example

VARIANTS = ("full", "noq")


def prompt_text(story: list[str], question: str, variant: str = "full") -> str:
    body = "\n".join(story)
    if variant == "full":
        return f"{body}\nQuestion: {question}\nAnswer:"
    if variant == "noq":
        return f"{body}\nAnswer:"
    raise ValueError(variant)


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    dropped_sentences: int
    support_dropped: bool


def encode_prompt(ex: Example, tok, max_len: int, variant: str = "full", reserve: int = 0):
    """Return (prompt_ids, n_dropped_sentences). `reserve` = tokens kept free for the target."""
    story = list(ex.story)
    dropped = 0
    while True:
        ids = tok(prompt_text(story, ex.question, variant), add_special_tokens=False)["input_ids"]
        if len(ids) + reserve <= max_len or not story:
            return ids, dropped
        story = story[1:]
        dropped += 1


def encode_train(ex: Example, tok, max_len: int, variant: str = "full") -> Encoded:
    target = tok(" " + ex.answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    prompt, dropped = encode_prompt(ex, tok, max_len, variant, reserve=len(target))
    support_dropped = dropped > 0 and min(ex.supporting_positions()) < dropped
    return Encoded(prompt + target, [-100] * len(prompt) + target, len(prompt), dropped, support_dropped)
