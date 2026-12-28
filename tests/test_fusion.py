import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

import config as C
from analysis.drowsiness import CHIN, EYES, FOREHEAD, MOUTH, NOSE, DrowsinessTracker, eye_opening
from core.pairs import Pair, load_pairs, moment


def test_the_two_cameras_match():
    assert moment(Path("VI_IR_happy_robha1_0100..jpg")) == moment(Path("IR_IR_happy_robha1_0100.jpg"))
    assert moment(Path("VI_IR_happy_robha1_0100.jpg")) != moment(Path("IR_IR_happy_robha1_0101.jpg"))


def test_emotions_with_too_few_people_are_left_out(tmp_path):
    for view in ("VI", "IR"):
        (tmp_path / view).mkdir()
        for emotion, code, people in (("happy", "ha", 6), ("neutral", "ne", 6), ("anger", "a", 1)):
            for p in range(people):
                (tmp_path / view / f"{view}_IR_{emotion}_rob{'xyzvwq'[p]}{code}1_0001.jpg").touch()
    pairs, emotions = load_pairs(tmp_path / "VI", tmp_path / "IR")
    assert emotions == ["neutral", "happy"]
    assert len(pairs) == 12 and len({p.person for p in pairs}) == 6


def _pairs(people=10, frames=4, classes=3):
    return [Pair(Path("a"), Path("b"), c, f"p{p}", f"c{c}_p{p}")
            for c in range(classes) for p in range(people) for _ in range(frames)]


def test_fusion_learns_a_signal_that_is_split_over_both_cameras(monkeypatch):
    """Each picture alone tells only part of the answer. Labels at random must score near chance."""
    from models import fusion
    monkeypatch.setattr(C, "RF_TREES", 30)
    monkeypatch.setattr(C, "FUSION_SEEDS", 1)
    pairs, rng = _pairs(), np.random.default_rng(0)
    y = np.array([p.label for p in pairs])
    X = rng.normal(size=(len(y), 2, len(C.ROI_ORDER), 40)).astype(np.float32)
    X[y == 0, 0, 1, :20] += 2.5      # visible picture shows class 0
    X[y == 1, 1, 2, :20] += 2.5      # thermal picture shows class 1
    scores = fusion.compare(X, pairs, ["neutral", "happy", "sad"])["scores"]
    assert scores["Fusion + attention, 6 regions"]["accuracy"] > 0.9
    assert scores["Visible only"]["accuracy"] < 0.85 and scores["Thermal only"]["accuracy"] < 0.85

    noise = rng.normal(size=X.shape).astype(np.float32)
    scores = fusion.compare(noise, pairs, ["neutral", "happy", "sad"])["scores"]
    assert scores["Fusion + attention, 6 regions"]["accuracy"] < 0.5


def test_saved_model_gives_the_same_answer(tmp_path, monkeypatch):
    from models.fusion import FusionModel
    monkeypatch.setattr(C, "RF_TREES", 10)
    monkeypatch.setattr(C, "FUSION_EPOCHS", 3)
    pairs = _pairs()
    X = np.random.default_rng(1).normal(size=(len(pairs), 2, len(C.ROI_ORDER), 40)).astype(np.float32)
    model = FusionModel().fit(X, np.array([p.label for p in pairs]), ["neutral", "happy", "sad"])
    model.save(tmp_path / "m.pkl")
    a, b = model.predict(X[0]), FusionModel.load(tmp_path / "m.pkl").predict(X[0])
    assert a == pytest.approx(b) and sum(a.values()) == pytest.approx(1) and a["angry"] == 0


def _face(eye=0.3, mouth=0.1, nose=0.5):
    p = np.zeros((468, 2), np.float32)
    p[FOREHEAD], p[NOSE], p[CHIN] = (50, 0), (50, 100 * nose), (50, 100)
    for ids, x, y, w, ratio in ((EYES[0], 20, 40, 20, eye), (EYES[1], 60, 40, 20, eye), (MOUTH, 35, 80, 30, mouth)):
        h = ratio * w / 2
        p[list(ids)] = [(x, y), (x + w / 3, y - h), (x + 2 * w / 3, y - h), (x + w, y), (x + 2 * w / 3, y + h), (x + w / 3, y + h)]
    return p


def test_drowsiness():
    assert eye_opening(_face(eye=0.3)) == pytest.approx(0.3, abs=0.01)
    awake, sleepy = DrowsinessTracker(), DrowsinessTracker()
    for _ in range(40):
        a, s = awake.update(_face()), sleepy.update(_face())
    for _ in range(60):
        a, s = awake.update(_face()), sleepy.update(_face(eye=0.05, nose=0.62))
    assert a["score"] == 0 and s["score"] > 0.9
