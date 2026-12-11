"""Synthetic bAbI-format data for tests (same templates as bAbI tasks 1-3).

The generator keeps its own world state while writing sentences, so the gold answers it writes are an
independent check of src/pde/tracker.py.
"""
from __future__ import annotations

import random
from pathlib import Path

PEOPLE = ["Mary", "John", "Sandra", "Daniel"]
PLACES = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]
OBJECTS = ["football", "apple", "milk"]
MOVES = ["moved to the", "went to the", "journeyed to the", "travelled to the", "went back to the"]
GETS = ["picked up the", "got the", "grabbed the", "took the"]
DROPS = ["dropped the", "discarded the", "put down the", "left the"]


def _story(rng: random.Random, task: int, n_questions: int = 5):
    lines, loc, holder, held_by, traj, last_seen = [], {}, {}, {}, {o: [] for o in OBJECTS}, {}
    line_no = 0

    def add(text):
        nonlocal line_no
        line_no += 1
        lines.append(f"{line_no} {text}")
        return line_no

    def move_obj(o, place):
        if place is not None and (not traj[o] or traj[o][-1] != place):
            traj[o].append(place)

    obj_loc = {}
    questions = 0
    while questions < n_questions:
        for _ in range(rng.randint(2, 4)):
            p = rng.choice(PEOPLE)
            r = rng.random()
            if task == 1 or r < 0.6 or p not in loc:
                place = rng.choice(PLACES)
                loc[p] = place
                lid = add(f"{p} {rng.choice(MOVES)} {place}.")
                last_seen[p] = lid
                for o, h in holder.items():
                    if h == p:
                        obj_loc[o] = place
                        move_obj(o, place)
                        last_seen[("obj", o)] = lid
            else:
                free = [o for o in OBJECTS if holder.get(o) is None]
                mine = [o for o in OBJECTS if holder.get(o) == p]
                if free and (not mine or rng.random() < 0.5):
                    o = rng.choice(free)
                    holder[o], held_by[o] = p, p
                    obj_loc[o] = loc[p]
                    move_obj(o, loc[p])
                    lid = add(f"{p} {rng.choice(GETS)} {o}{' there' if rng.random() < 0.5 else ''}.")
                    last_seen[("obj", o)] = (lid, last_seen[p])
                elif mine:
                    o = rng.choice(mine)
                    holder[o] = None
                    add(f"{p} {rng.choice(DROPS)} {o}{' there' if rng.random() < 0.5 else ''}.")
        if task == 1:
            known = [p for p in PEOPLE if p in loc]
            p = rng.choice(known)
            add(f"Where is {p}? \t{loc[p]}\t{last_seen[p]}")
            questions += 1
        elif task == 2:
            cands = [o for o in OBJECTS if o in obj_loc]
            if cands:
                o = rng.choice(cands)
                add(f"Where is the {o}? \t{obj_loc[o]}\t1")   # supporting ids are not checked for task 2/3
                questions += 1
        else:
            cands = []
            for o in OBJECTS:
                t = traj[o]
                for i in range(len(t) - 1, 0, -1):
                    cands.append((o, t[i], t[i - 1]))
                    break
            if cands:
                o, x, ans = rng.choice(cands)
                add(f"Where was the {o} before the {x}? \t{ans}\t1")
                questions += 1
    return lines


def write_task(path: Path, task: int, n_stories: int, seed: int):
    rng = random.Random(seed)
    with open(path, "w") as f:
        for _ in range(n_stories):
            f.write("\n".join(_story(rng, task)) + "\n")


def make_dataset(root: Path, n_stories=(60, 20, 20), seed: int = 0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for t in (1, 2, 3):
        for k, (split, n) in enumerate(zip(("train", "valid", "test"), n_stories)):
            write_task(root / f"qa{t}_{split}.txt", t, n, seed * 100 + t * 10 + k)
    return root
