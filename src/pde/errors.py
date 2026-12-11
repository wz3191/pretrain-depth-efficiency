"""Classify a wrong answer into an error type (guide, analysis A4).

Categories are checked in the order listed; the first match wins.
  Task 1: stale (an earlier place of the same person) > other_person (another person's current place)
          > other_location > invalid (not a place word)
  Task 2: pickup_location > holder_earlier (an earlier place of the current holder) > last_mentioned
          > other_person > other_location > invalid
  Task 3: current (the object's current place: "before" ignored) > two_back (one step too far back)
          > on_trajectory > off_trajectory > invalid
"""
from __future__ import annotations

from .babi import Example
from .tracker import State, before_index, parse_question, replay

_STATE_CACHE: dict[str, State] = {}


def _state(ex: Example) -> State:
    """Replay each story once (analysis A4 classifies hundreds of thousands of predictions)."""
    key = f"{ex.qid}|{len(ex.story)}"
    if key not in _STATE_CACHE:
        _STATE_CACHE[key] = replay(ex.story)
    return _STATE_CACHE[key]

CATEGORIES = {
    1: ["stale", "other_person", "other_location", "invalid"],
    2: ["pickup_location", "holder_earlier", "last_mentioned", "other_person", "other_location", "invalid"],
    3: ["current", "two_back", "on_trajectory", "off_trajectory", "invalid"],
}


def classify(ex: Example, pred: str | None, locations: set[str]) -> str | None:
    """Return None if the prediction is correct, else the error category."""
    if pred == ex.answer:
        return None
    if pred is None or pred not in locations:
        return "invalid"
    st = _state(ex)
    p = parse_question(ex.question)

    if ex.task == 1:
        history = st.person_history.get(p.entity, [])
        if pred in history[:-1]:
            return "stale"
        if any(loc == pred for person, loc in st.person_loc.items() if person != p.entity):
            return "other_person"
        return "other_location"

    if ex.task == 2:
        last_holder = st.last_holder.get(p.entity)  # current holder, or whoever dropped it
        if pred == st.pickup_loc.get(p.entity):
            return "pickup_location"
        if last_holder and pred in st.person_history.get(last_holder, [])[:-1]:
            return "holder_earlier"
        if pred == st.last_location_mentioned:
            return "last_mentioned"
        if any(loc == pred for person, loc in st.person_loc.items() if person != last_holder):
            return "other_person"
        return "other_location"

    traj = st.trajectory.get(p.entity, [])
    if traj and pred == traj[-1]:
        return "current"
    i = before_index(traj, p.ref_location)
    if i is not None and i >= 1 and pred == traj[i - 1]:
        return "two_back"
    if pred in traj:
        return "on_trajectory"
    return "off_trajectory"
