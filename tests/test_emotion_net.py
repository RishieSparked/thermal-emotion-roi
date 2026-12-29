import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from core.pairs import Pair
from models.emotion_net import evaluate, evaluate_feelings, from_average, shuffled, surest


def test_average_of_each_person_is_removed():
    who = np.array(["a", "a", "b", "b"])
    clips = np.array(["1", "2", "3", "4"])
    out = from_average(np.array([[1.0], [3.0], [10.0], [14.0]]), who, clips)
    assert out.ravel().tolist() == [-1, 1, -2, 2]


def test_long_clips_do_not_count_more():
    X, who, clips = np.array([[0.0]] * 9 + [[2.0]]), np.array(["a"] * 10), np.array(["1"] * 9 + ["2"])
    assert from_average(X, who, clips)[[0, 9]].ravel().tolist() == [-1, 1]


def test_shuffling_stays_within_a_person():
    y, who = np.array([0, 0, 1, 1, 2, 2]), np.array(list("aaaabb"))
    out = shuffled(y, who, np.array(["1", "1", "2", "2", "3", "3"]), np.random.default_rng(1))
    assert out[0] == out[1] and set(out[:4]) == {0, 1} and out[4:].tolist() == [2, 2]


def test_comparing_with_the_person_helps_when_people_differ():
    rng = np.random.default_rng(0)
    pairs = [Pair(Path("a"), Path("b"), c, f"p{p}", f"c{c}_p{p}") for p in range(12) for c in range(3) for _ in range(2)]
    person = rng.normal(0, 8, (12, 6))
    X = np.array([person[int(p.person[1:])] + 3 * np.eye(6)[p.label] + rng.normal(0, 0.3, 6) for p in pairs])
    r = evaluate({"Visible": X, "Thermal": X}, pairs, ["x", "y", "z"], redraws=1, shuffles=5)["scores"]
    assert r["Visible, person's average"]["clips"] > 0.95 > r["Visible, no comparison"]["clips"]


def test_broad_feelings_leave_surprise_out():
    emotions = ["neutral", "happy", "sad", "surprise"]
    pairs = [Pair(Path("a"), Path("b"), c, f"p{p}", f"c{c}_p{p}") for p in range(10) for c in range(4)]
    X = np.array([4 * np.eye(4)[p.label] for p in pairs]) + np.random.default_rng(0).normal(0, 0.1, (40, 4))
    r = evaluate_feelings({"Visible": X}, pairs, emotions, redraws=1)
    assert r["feelings"] == ["positive", "negative", "neutral"] and r["clips"] == 30
    assert r["scores"]["no comparison"]["clips"] == 1


def test_surest_clips():
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.55, 0.45], [0.2, 0.8]])
    assert surest([(p, np.array([0, 1, 1, 1]), None)], 0.5) == 1
