#!/usr/bin/env python3
"""
models/emotion_net.py
=====================
Describes each face with a network that was trained on a large set of emotion photos
(EmotiEffLib, AffectNet), then learns the emotions of this dataset from that.

    python models/emotion_net.py --weights enet_b0_8_best_vgaf.onnx \
        --visible my_dataset/visual --thermal my_dataset/thermal_sorted

Two ways of testing, both on people left out of training:

  one picture        the model sees a single moment of a person it has never met
  person's average   each picture is compared with the average of all of that person's
                     pictures. No labels are used, but the system needs several pictures
                     of the person, showing different emotions, before it can judge one.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C
from core.dataset import folds_by_person
from core.pairs import load_pairs
from models.fusion import score

NET_PATH, HEAD_PATH = C.MODEL_DIR / "emotion_net.onnx", C.MODEL_DIR / "emotion_net.pkl"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class EmotionNet:
    """Face picture -> the 1280 numbers just before the network's own answer."""

    def __init__(self, weights: Path):
        import onnx
        import onnxruntime
        model = onnx.load(str(weights))
        last = [n for n in model.graph.node if n.op_type in ("Gemm", "MatMul")][-1]
        model.graph.output.append(onnx.helper.make_tensor_value_info(last.input[0], onnx.TensorProto.FLOAT, None))
        self.net = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        self.name = self.net.get_inputs()[0].name

    def __call__(self, face: np.ndarray) -> np.ndarray:
        x = (cv2.resize(face, (224, 224))[:, :, ::-1] / 255 - MEAN) / STD
        return self.net.run(None, {self.name: x.transpose(2, 0, 1)[None].astype(np.float32)})[-1].ravel()


def describe(pairs, net) -> dict:
    """The visible face at full sharpness, and the thermal face after the usual preparation."""
    from core.preprocess import FacePreprocessor
    prep, out = FacePreprocessor(), {"Visible": [], "Thermal": []}
    for p in pairs:
        img = cv2.imread(str(p.visible))
        found = prep.detector.detect(img)
        crop = prep.detector.crop_face(img, found[0]["box"]) if found else img
        out["Visible"].append(net(crop if crop.size else img))
        out["Thermal"].append(net(prep.face_from_file(p.thermal)))
    return {k: np.array(v) for k, v in out.items()}


def from_average(X: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Each picture minus the average of that person's pictures."""
    out = np.empty_like(X)
    for name in np.unique(who):
        out[who == name] = X[who == name] - X[who == name].mean(0)
    return out


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000))


def predict(X, y, folds) -> np.ndarray:
    proba = np.zeros((len(y), y.max() + 1))
    for train, test in folds:
        proba[test] = classifier().fit(X[train], y[train]).predict_proba(X[test])
    return proba


def shuffled(y, who, clips, rng) -> np.ndarray:
    """Swaps the emotions between the clips of each person."""
    out = y.copy()
    for name in np.unique(who):
        mine = np.unique(clips[who == name])
        for clip, other in zip(mine, rng.permutation(mine)):
            out[clips == clip] = y[clips == other][0]
    return out


def evaluate(features: dict, pairs, emotions, k: int = 5, redraws: int = 10, shuffles: int = 100) -> dict:
    y = np.array([p.label for p in pairs])
    who = np.array([p.person for p in pairs])
    clips = np.array([p.clip for p in pairs])
    folds = list(folds_by_person(pairs, k))
    others = [list(StratifiedGroupKFold(k, shuffle=True, random_state=s).split(y, y, who)) for s in range(redraws)]
    scores = {}
    for way, change in (("one picture", lambda X: X), ("person's average", lambda X: from_average(X, who))):
        ready = {view: change(X) for view, X in features.items()}

        def answers(f):
            each = {view: predict(X, y, f) for view, X in ready.items()}
            each["Visible + thermal"] = np.mean(list(each.values()), axis=0)
            return each
        first, rest = answers(folds), [answers(f) for f in others]
        for view, proba in first.items():
            s = score(y, proba, who, clips)
            s["other_groupings"] = round(float(np.mean([(r[view].argmax(1) == y).mean() for r in rest])), 4)
            scores[f"{view}, {way}"] = s
    rng, X = np.random.default_rng(0), from_average(features["Visible"], who)
    chance = []
    for _ in range(shuffles):
        fake = shuffled(y, who, clips, rng)
        chance.append(float((predict(X, fake, folds).argmax(1) == fake).mean()))
    return {"split": "by person", "images": len(y), "people": len(set(who)), "emotions": list(emotions),
            "always_guessing_the_most_common": round(float(np.bincount(y).max() / len(y)), 4), "scores": scores,
            "shuffled_emotions": {"mean": round(float(np.mean(chance)), 4), "highest": round(max(chance), 4)}}


class LiveEmotion:
    """Used by the app for ordinary photos and webcams. Judges one picture at a time."""

    def __init__(self):
        self.net = EmotionNet(NET_PATH)
        self.emotions, self.head = joblib.load(HEAD_PATH)

    @staticmethod
    def ready() -> bool:
        return NET_PATH.exists() and HEAD_PATH.exists()

    @staticmethod
    def save(weights: Path, X: np.ndarray, y: np.ndarray, emotions) -> None:
        C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if Path(weights).resolve() != NET_PATH.resolve():
            shutil.copy2(weights, NET_PATH)
        joblib.dump((list(emotions), classifier().fit(X, y)), HEAD_PATH)

    def predict_proba(self, crop: np.ndarray) -> dict:
        out = {e: 0.0 for e in C.EMOTIONS}
        out.update(zip(self.emotions, map(float, self.head.predict_proba(self.net(crop)[None])[0])))
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a network trained on emotion photos")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--visible", type=Path, required=True)
    parser.add_argument("--thermal", type=Path, required=True)
    args = parser.parse_args()
    pairs, emotions = load_pairs(args.visible, args.thermal)
    features = describe(pairs, EmotionNet(args.weights))
    results = evaluate(features, pairs, emotions)
    (C.OUTPUT_DIR / "emotion_net_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, s in results["scores"].items():
        low, high = s["range_95"]
        print(f"  {name:<40} {s['accuracy']:.1%}  (95% range {low:.0%} to {high:.0%})  macro F1 {s['macro_f1']:.1%}"
              f"  other groupings {s['other_groupings']:.1%}")
    print(f"  {'Emotions shuffled within each person':<40} {results['shuffled_emotions']['mean']:.1%}")
    # The app's model learns from everyone. The scores above never come from it.
    LiveEmotion.save(args.weights, features["Visible"], np.array([p.label for p in pairs]), emotions)
    print(f"  Saved for the live app in {C.MODEL_DIR}")
