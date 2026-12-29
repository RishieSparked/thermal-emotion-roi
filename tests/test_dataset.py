"""Run with:  python -m pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

import config as C
from core.dataset import Sample, emotion_from_filename, folds_by_person, person_from_filename, three_way_split, merge_typos


@pytest.mark.parametrize("name, emotion, person", [
    ("IR_IR_anger_roba1_1580.jpg", "angry", "rob"),
    ("IR_IR_anger_Robangry1_1580.jpg", "angry", "rob"),
    ("IR_IR_anger_robanger1_1580.jpg", "angry", "rob"),
    ("IR_IR_anger_roba1vx_1580.jpg", "angry", "rob"),
    ("IR_IR_sadness_robsa2_620.jpg", "sad", "rob"),
    ("IR_IR_happy_robha2_1019.jpg", "happy", "rob"),
    ("IR_IR_fear_Robs4 bonus_608.jpg", "fear", "rob"),
    ("IR_IR_fear_robfe2_619.jpg", "fear", "rob"),
    ("IR_IR_surprise_robsup1_905.jpg", "surprise", "rob"),
    ("IR_IR_neutral_robNeutral_1008.jpg", "neutral", "rob"),
    ("IR_IR_neutral_robneu_1008.jpg", "neutral", "rob"),
    ("IR_IR_neutral_robnevx_1008.jpg", "neutral", "rob"),
])
def test_file_names(name, emotion, person):
    assert emotion_from_filename(name) == emotion
    assert person_from_filename(name) == person


def test_misspelt_names_are_one_person():
    same = merge_typos(["robin", "roibn", "rob", "bro", "robert"])
    assert same["robin"] == same["roibn"]
    assert len(set(same.values())) == 4      # short names are left alone


def fake_samples():
    return [Sample(Path(f"{e}_{p}_{f}.jpg"), i, f"person{p}")
            for i, e in enumerate(C.EMOTIONS) for p in range(12) for f in range(5)]


def test_people_csv_and_missing_emotions(tmp_path):
    from core.dataset import load_samples
    for emotion in ("happy", "sad"):
        (tmp_path / emotion).mkdir()
        for i in range(2):
            (tmp_path / emotion / f"{i}.png").touch()
    rows = [f"{e}/{i}.png,subject{i}" for e in ("happy", "sad") for i in range(2)]
    (tmp_path / "people.csv").write_text("file,person\n" + "\n".join(rows))
    assert {s.person for s in load_samples(tmp_path)} == {"subject0", "subject1"}
    (tmp_path / "happy" / "new.png").touch()
    with pytest.raises(ValueError):
        load_samples(tmp_path)


def test_no_person_is_in_both_sides():
    samples = fake_samples()
    for train, test in folds_by_person(samples, 5):
        assert not {samples[i].person for i in train} & {samples[i].person for i in test}


def test_three_way_split_keeps_people_apart():
    samples = fake_samples()
    parts = [{samples[i].person for i in idx} for idx in three_way_split(samples)]
    assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]


def test_cnn_keeps_its_label_order(tmp_path):
    torch = pytest.importorskip("torch")
    from models.cnn_models import build_model
    model = build_model("SimpleCNN", pretrained=False)
    model.save(str(tmp_path / "new.pt"))
    assert build_model("SimpleCNN", pretrained=False).load_weights(str(tmp_path / "new.pt")).EMOTIONS == C.EMOTIONS

    old = torch.load(tmp_path / "new.pt")
    del old["classes"]
    torch.save(old, tmp_path / "old.pt")
    assert build_model("SimpleCNN", pretrained=False).load_weights(str(tmp_path / "old.pt")).EMOTIONS == sorted(C.EMOTIONS)
