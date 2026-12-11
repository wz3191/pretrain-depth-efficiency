"""Read bAbI files and build question-level examples.

File format (one line per sentence, numbered within a story; numbering restarts at 1 for a new story):
    1 Mary moved to the bathroom.
    2 John went to the hallway.
    3 Where is Mary? \tbathroom\t1
A question line has three tab-separated fields: question, answer, supporting line ids.
For each question the story is every *statement* line before it in the same story.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Example:
    qid: str                      # stable id, e.g. "t2_test_00417"
    task: int
    split: str
    story: list[str]              # statement sentences before the question, in order
    story_line_ids: list[int]     # original line numbers of those sentences
    question: str
    answer: str
    supporting: list[int]         # original line numbers of the supporting facts
    extra: dict = field(default_factory=dict)

    def supporting_positions(self) -> list[int]:
        """Indices into `story` of the supporting facts."""
        pos = {lid: i for i, lid in enumerate(self.story_line_ids)}
        return [pos[s] for s in self.supporting]

    def distance_to_earliest_support(self) -> int:
        """Number of story sentences between the question and the earliest supporting fact (1 = last sentence)."""
        return len(self.story) - min(self.supporting_positions())


def find_file(task: int, split: str, data_dir: Path = config.DATA_DIR) -> Path:
    """Accept both `qa1_train.txt` (en-valid-10k) and `qa1_single-supporting-fact_train.txt` (en-10k) names."""
    hits = sorted(glob.glob(str(data_dir / f"qa{task}_*{split}.txt")))
    hits = [h for h in hits if Path(h).name.startswith(f"qa{task}_")]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one file for task {task} split {split} in {data_dir}, found {hits}")
    return Path(hits[0])


def parse_file(path: Path, task: int, split: str) -> list[Example]:
    examples: list[Example] = []
    sentences: list[str] = []
    line_ids: list[int] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            num_str, text = raw.split(" ", 1)
            num = int(num_str)
            if num == 1:
                sentences, line_ids = [], []
            if "\t" in text:
                parts = text.split("\t")
                question = parts[0].strip()
                answer = parts[1].strip()
                supporting = [int(x) for x in parts[2].split()] if len(parts) > 2 else []
                examples.append(Example(
                    qid=f"t{task}_{split}_{len(examples):05d}", task=task, split=split,
                    story=list(sentences), story_line_ids=list(line_ids),
                    question=question, answer=answer, supporting=supporting))
            else:
                sentences.append(text.strip())
                line_ids.append(num)
    return examples


def load_split(task: int, split: str, data_dir: Path = config.DATA_DIR) -> list[Example]:
    return parse_file(find_file(task, split, data_dir), task, split)


def load_all(split: str, tasks=config.TASKS, data_dir: Path = config.DATA_DIR) -> dict[int, list[Example]]:
    return {t: load_split(t, split, data_dir) for t in tasks}


def sample_train(pool: list[Example], n: int, seed: int) -> list[Example]:
    """Nested subsets: one permutation per seed, take the first n. Same seed -> same data for every checkpoint."""
    if n > len(pool):
        raise ValueError(f"requested {n} examples but the pool has {len(pool)}")
    perm = np.random.RandomState(seed).permutation(len(pool))
    return [pool[i] for i in perm[:n]]


def dev_subset(valid: list[Example], k: int = config.DEV_PER_TASK, seed: int = config.DEV_SEED) -> list[Example]:
    """Fixed dev subset shared by every run."""
    perm = np.random.RandomState(seed).permutation(len(valid))
    return [valid[i] for i in sorted(perm[:k])]


def answer_vocabulary(examples_by_task: dict[int, list[Example]]) -> list[str]:
    return sorted({ex.answer for exs in examples_by_task.values() for ex in exs})
