"""Three shortcut rules (guide, analysis A2). Each one is a concrete way to answer without the full reasoning.

S1 last location   (tasks 1/2/3): the last place mentioned in the story.
S2 pick-up place   (task 2):      where the holder was when they picked the object up (only the first hop).
S3 second-to-last  (task 3):      the second-to-last place on the object's path, ignoring which X the question names.

A test question is "shortcut-solvable" if any rule that applies to its task answers it correctly.
"""
from __future__ import annotations

from .babi import Example
from .tracker import parse_question, replay

RULES_BY_TASK = {1: ("S1",), 2: ("S1", "S2"), 3: ("S1", "S3")}


def rule_answers(ex: Example) -> dict[str, str | None]:
    st = replay(ex.story)
    p = parse_question(ex.question)
    out: dict[str, str | None] = {"S1": st.last_location_mentioned}
    if ex.task == 2:
        out["S2"] = st.pickup_loc.get(p.entity)
    if ex.task == 3:
        traj = st.trajectory.get(p.entity, [])
        out["S3"] = traj[-2] if len(traj) >= 2 else None
    return out


def label(ex: Example) -> dict:
    answers = rule_answers(ex)
    correct = {r: answers.get(r) == ex.answer for r in RULES_BY_TASK[ex.task]}
    return {
        "qid": ex.qid, "task": ex.task,
        **{f"rule_{r}": answers.get(r) for r in answers},
        **{f"correct_{r}": c for r, c in correct.items()},
        "shortcut_solvable": any(correct.values()),
        "distance": ex.distance_to_earliest_support(),
    }
