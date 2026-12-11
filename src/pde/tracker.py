"""Rule-based world-state tracker for bAbI tasks 1-3 (not a model; no training).

It replays a story sentence by sentence and records where every person is, who holds which object, and the
sequence of places every object has been. It is used to
  * verify parsing (its answers must match the official answers 100%: scripts/data/check_data.py),
  * compute the shortcut rules (shortcuts.py), and
  * classify wrong answers (errors.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MOVE = re.compile(r"^(\w+) (?:moved|went|journeyed|travelled|traveled)(?: back)? to the (\w+)\.?$")
GET = re.compile(r"^(\w+) (?:got|picked up|grabbed|took) the (\w+)(?: there)?\.?$")
DROP = re.compile(r"^(\w+) (?:dropped|discarded|put down|left) the (\w+)(?: there)?\.?$")

Q_PERSON = re.compile(r"^Where is (\w+)\?$")
Q_OBJECT = re.compile(r"^Where is the (\w+)\?$")
Q_BEFORE = re.compile(r"^Where was the (\w+) before the (\w+)\?$")


class UnknownSentence(ValueError):
    pass


@dataclass
class State:
    person_loc: dict[str, str] = field(default_factory=dict)
    person_history: dict[str, list[str]] = field(default_factory=dict)   # every place a person went, in order
    holder: dict[str, str | None] = field(default_factory=dict)          # object -> person holding it (or None)
    object_loc: dict[str, str | None] = field(default_factory=dict)      # object -> current place (None = unknown)
    trajectory: dict[str, list[str]] = field(default_factory=dict)       # object -> places, consecutive duplicates removed
    pickup_loc: dict[str, str | None] = field(default_factory=dict)      # object -> holder's place at the last pick-up
    last_holder: dict[str, str] = field(default_factory=dict)            # object -> last person who picked it up
    last_location_mentioned: str | None = None

    def _move_object(self, obj: str, loc: str | None) -> None:
        self.object_loc[obj] = loc
        if loc is None:
            return
        traj = self.trajectory.setdefault(obj, [])
        if not traj or traj[-1] != loc:
            traj.append(loc)

    def apply(self, sentence: str) -> None:
        s = sentence.strip()
        if m := MOVE.match(s):
            person, loc = m.groups()
            self.person_loc[person] = loc
            self.person_history.setdefault(person, []).append(loc)
            self.last_location_mentioned = loc
            for obj, h in self.holder.items():
                if h == person:
                    self._move_object(obj, loc)
            return
        if m := GET.match(s):
            person, obj = m.groups()
            self.holder[obj] = person
            self.last_holder[obj] = person
            loc = self.person_loc.get(person)
            self.pickup_loc[obj] = loc
            self._move_object(obj, loc)
            return
        if m := DROP.match(s):
            person, obj = m.groups()
            self.holder[obj] = None
            self.object_loc[obj] = self.person_loc.get(person)
            return
        raise UnknownSentence(sentence)


def replay(story: list[str]) -> State:
    st = State()
    for s in story:
        st.apply(s)
    return st


@dataclass
class Parsed:
    kind: str                 # "person" | "object" | "before"
    entity: str
    ref_location: str | None = None   # the X in "before the X"


def parse_question(q: str) -> Parsed:
    q = q.strip()
    if m := Q_BEFORE.match(q):
        return Parsed("before", m.group(1), m.group(2))
    if m := Q_OBJECT.match(q):
        return Parsed("object", m.group(1))
    if m := Q_PERSON.match(q):
        return Parsed("person", m.group(1))
    raise ValueError(f"unknown question: {q}")


def before_index(traj: list[str], x: str) -> int | None:
    """Index in `traj` of the place right before the most recent visit to x."""
    for i in range(len(traj) - 1, 0, -1):
        if traj[i] == x:
            return i - 1
    return None


def answer(story: list[str], question: str) -> str | None:
    st = replay(story)
    p = parse_question(question)
    if p.kind == "person":
        return st.person_loc.get(p.entity)
    if p.kind == "object":
        return st.object_loc.get(p.entity)
    traj = st.trajectory.get(p.entity, [])
    i = before_index(traj, p.ref_location)
    return traj[i] if i is not None else None
