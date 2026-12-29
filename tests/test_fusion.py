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
    pairs, emotions = load_pairs(tmp_path / "VI", tmp_path / "IR", skip_empty=False)
    assert emotions == ["neutral", "happy"]
    assert len(pairs) == 12 and len({p.person for p in pairs}) == 6


def test_empty_pictures_are_found(tmp_path):
    import cv2
    from core.pairs import shows_something
    cv2.imwrite(str(tmp_path / "black.png"), np.zeros((50, 50), np.uint8))
    cv2.imwrite(str(tmp_path / "face.png"), np.random.default_rng(0).integers(0, 255, (50, 50), np.uint8))
    assert not shows_something(tmp_path / "black.png") and shows_something(tmp_path / "face.png")


def test_sharpness_does_not_depend_on_image_size():
    import cv2
    from core.preprocess import same_detail
    big = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (400, 400), np.uint8), (0, 0), 6)
    small = cv2.resize(big, (200, 200), interpolation=cv2.INTER_AREA)
    edges = [cv2.Laplacian(same_detail(i), cv2.CV_64F).std() for i in (big, small)]
    assert edges[0] == pytest.approx(edges[1], rel=0.05)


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


def test_cnn_features_have_the_right_shape(tmp_path, monkeypatch):
    import cv2
    from core.preprocess import FacePreprocessor
    from models import fusion
    monkeypatch.setattr(FacePreprocessor, "CACHE", tmp_path / "cache")
    picture = str(tmp_path / "a.png")
    cv2.imwrite(picture, np.random.default_rng(0).integers(0, 255, (120, 120, 3), np.uint8))
    pairs = [Pair(Path(picture), Path(picture), 0, "p", "c")]
    assert fusion.cnn_describe_pairs(pairs, weights=None).shape == (1, 2, len(C.ROI_ORDER) + 1, 1280)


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
