"""Unit tests for parsing, the state tracker, shortcut rules, error types, formatting and metrics (CPU, seconds)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pde import metrics  # noqa: E402
from pde.babi import Example, load_all, parse_file, sample_train  # noqa: E402
from pde.errors import classify  # noqa: E402
from pde.shortcuts import label, rule_answers  # noqa: E402
from pde.tracker import answer  # noqa: E402
from synth import make_dataset  # noqa: E402


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("babi"))


def ex(task, story, q, a, sup=(1,)):
    return Example(qid="x", task=task, split="test", story=story, story_line_ids=list(range(1, len(story) + 1)),
                   question=q, answer=a, supporting=list(sup))


# ---------- parsing ----------
def test_parse_format(tmp_path):
    p = tmp_path / "qa1_test.txt"
    p.write_text("1 Mary moved to the bathroom.\n2 John went to the hallway.\n3 Where is Mary? \tbathroom\t1\n"
                 "4 Daniel went back to the kitchen.\n5 Where is Daniel? \tkitchen\t4\n"
                 "1 Sandra journeyed to the office.\n2 Where is Sandra? \toffice\t1\n")
    exs = parse_file(p, 1, "test")
    assert len(exs) == 3
    assert exs[0].story == ["Mary moved to the bathroom.", "John went to the hallway."]
    assert exs[1].story_line_ids == [1, 2, 4]           # question lines are not part of the story
    assert exs[1].supporting_positions() == [2]
    assert exs[1].distance_to_earliest_support() == 1
    assert exs[2].story == ["Sandra journeyed to the office."]   # new story resets


def test_nested_sampling(data_dir):
    pool = load_all("train", data_dir=data_dir)[1]
    small, big = sample_train(pool, 16, 0), sample_train(pool, 64, 0)
    assert [e.qid for e in small] == [e.qid for e in big[:16]]
    assert [e.qid for e in sample_train(pool, 16, 1)] != [e.qid for e in small]


# ---------- tracker ----------
def test_tracker_matches_generator(data_dir):
    for split in ("train", "valid", "test"):
        for t, exs in load_all(split, data_dir=data_dir).items():
            assert exs, (split, t)
            for e in exs:
                assert answer(e.story, e.question) == e.answer, (e.qid, e.question)


def test_tracker_examples():
    story = ["Mary picked up the apple.", "Mary went to the office.", "Mary went to the kitchen."]
    assert answer(story, "Where was the apple before the kitchen?") == "office"
    story = ["Mary went to the garden.", "Mary got the football there.", "Mary went to the kitchen.",
             "Mary dropped the football.", "Mary went to the office."]
    assert answer(story, "Where is the football?") == "kitchen"
    assert answer(story, "Where is Mary?") == "office"


# ---------- shortcuts ----------
def test_shortcut_rules():
    e2 = ex(2, ["Mary went to the garden.", "Mary picked up the football.", "Mary went to the kitchen.",
                "John went to the hallway."], "Where is the football?", "kitchen")
    r = rule_answers(e2)
    assert r["S1"] == "hallway" and r["S2"] == "garden"
    assert label(e2)["shortcut_solvable"] is False
    e3 = ex(3, ["Mary picked up the apple.", "Mary went to the office.", "Mary went to the kitchen."],
            "Where was the apple before the kitchen?", "office")
    assert rule_answers(e3)["S3"] == "office"
    assert label(e3)["shortcut_solvable"] is True


# ---------- error types ----------
def test_error_types():
    locs = {"bathroom", "bedroom", "garden", "hallway", "kitchen", "office"}
    e1 = ex(1, ["Mary went to the garden.", "John went to the office.", "Mary went to the kitchen."],
            "Where is Mary?", "kitchen", sup=(3,))
    assert classify(e1, "kitchen", locs) is None
    assert classify(e1, "garden", locs) == "stale"
    assert classify(e1, "office", locs) == "other_person"
    assert classify(e1, "bedroom", locs) == "other_location"
    assert classify(e1, "banana", locs) == "invalid"
    e3 = ex(3, ["Mary picked up the apple.", "Mary went to the garden.", "Mary went to the office.",
                "Mary went to the kitchen."], "Where was the apple before the kitchen?", "office")
    assert classify(e3, "kitchen", locs) == "current"
    assert classify(e3, "garden", locs) == "two_back"
    assert classify(e3, "hallway", locs) == "off_trajectory"


# ---------- metrics ----------
def test_aulc_and_t50():
    ns = [16, 64, 256, 1024]
    assert metrics.aulc(ns, [0.5] * 4) == pytest.approx(0.5)
    assert metrics.aulc(ns, [0, 0, 1, 1]) == pytest.approx(0.5)
    steps = [0, 1000, 10000, 100000]
    au = np.array([0.2, 0.3, 0.6, 0.7])          # G = 0, 0.2, 0.8, 1 -> crosses 0.5 between 1k and 10k
    x = metrics.log_tokens(steps)
    t = metrics.t50_log10(steps, au)
    assert x[1] < t < x[2]
    assert t == pytest.approx(x[1] + 0.5 * (x[2] - x[1]))
    assert metrics.log_tokens([0, 64])[0] == pytest.approx(metrics.log_tokens([64])[0] - 1)


def test_nstar_and_ci():
    ns = [16, 64, 256, 1024]
    assert metrics.n_star(ns, [0.1, 0.5, 0.9, 0.95], 0.9) == pytest.approx(256)
    assert metrics.n_star(ns, [0.1, 0.2, 0.3, 0.4], 0.9) == np.inf
    lo, hi = metrics.ci(np.arange(1000))
    assert 0 < lo < 50 and 950 < hi < 1000


def test_bootstrap_shapes():
    rng = np.random.default_rng(0)
    arr = (rng.random((4, 4, 3, 50)) < np.linspace(0.2, 0.9, 4)[:, None, None, None]).astype(float)
    b = metrics.bootstrap(lambda m: metrics.t50_log10([0, 1000, 10000, 100000], metrics.aulc([16, 64, 256, 1024], m)),
                          arr, n_boot=50)
    assert b.shape == (50,)
