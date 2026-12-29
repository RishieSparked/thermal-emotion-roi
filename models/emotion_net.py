#!/usr/bin/env python3
"""
models/emotion_net.py
=====================
Describes each face with a network that was trained on a large set of emotion photos
(EmotiEffLib, AffectNet), then learns the emotions of this dataset from that.

    python models/emotion_net.py --weights enet_b0_8_best_vgaf.onnx \
        --visible my_dataset/visual --thermal my_dataset/thermal_sorted

All frames are used, and every clip counts the same however many frames it has. The main
score is for whole clips: the answers for a clip's frames are averaged.

Two ways of testing, both on people left out of training:

  no comparison      the model sees one clip, or one picture, of a person it has never met
  person's average   each picture is compared with the average of all of that person's
                     pictures. No labels are used, but the system needs several pictures
                     of the person, showing different emotions, before it can judge one.

It is also scored on three broad feelings (positive, negative, neutral), and on the clips
it is most sure about.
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
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C
from core.pairs import load_pairs
from models.fusion import person_interval

NET_PATH, HEAD_PATH = C.MODEL_DIR / "emotion_net.onnx", C.MODEL_DIR / "emotion_net.pkl"
FEELINGS = {"positive": ["happy"], "negative": ["sad", "angry", "fear", "disgust"], "neutral": ["neutral"]}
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


def from_average(X: np.ndarray, who: np.ndarray, clips: np.ndarray) -> np.ndarray:
    """Each picture minus the average of that person's clips."""
    out = np.empty_like(X)
    for name in np.unique(who):
        mine = who == name
        out[mine] = X[mine] - np.mean([X[clips == c].mean(0) for c in np.unique(clips[mine])], axis=0)
    return out


def fit(X, y, clips):
    """Every clip counts the same, and so does every emotion."""
    _, first, index, frames = np.unique(clips, return_index=True, return_inverse=True, return_counts=True)
    weight = 1 / frames[index]
    weight /= np.bincount(y[first], minlength=y.max() + 1)[y]
    weight *= 2 * len(first) / weight.sum()          # as if each clip had two pictures
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(
        X, y, logisticregression__sample_weight=weight)


def predict(X, y, clips, folds) -> np.ndarray:
    proba = np.zeros((len(y), y.max() + 1))
    for train, test in folds:
        proba[test] = fit(X[train], y[train], clips[train]).predict_proba(X[test])
    return proba


def per_clip(proba, y, who, clips):
    """One row per clip, with its frames' answers averaged."""
    names, first = np.unique(clips, return_index=True)
    return np.stack([proba[clips == c].mean(0) for c in names]), y[first], who[first]


def folds_by_clip(y, who, clips, k, seed):
    """Groups of people, balanced by clip."""
    _, first = np.unique(clips, return_index=True)
    for _, test in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(first, y[first], who[first]):
        mine = np.isin(who, who[first][test])
        yield np.where(~mine)[0], np.where(mine)[0]


def shuffled(y, who, clips, rng) -> np.ndarray:
    """Swaps the emotions between the clips of each person."""
    out = y.copy()
    for name in np.unique(who):
        mine = np.unique(clips[who == name])
        for clip, other in zip(mine, rng.permutation(mine)):
            out[clips == clip] = y[clips == other][0]
    return out


def evaluate(features: dict, pairs, emotions, k: int = 5, redraws: int = 10, shuffles: int = 20) -> dict:
    y = np.array([p.label for p in pairs])
    who = np.array([p.person for p in pairs])
    clips = np.array([p.clip for p in pairs])
    groupings = [list(folds_by_clip(y, who, clips, k, seed)) for seed in range(redraws)]
    scores = {}
    for way, change in (("no comparison", lambda X: X), ("person's average", lambda X: from_average(X, who, clips))):
        ready = {view: change(X) for view, X in features.items()}

        def answers(folds):
            each = {view: predict(X, y, clips, folds) for view, X in ready.items()}
            each["Visible + thermal"] = np.mean(list(each.values()), axis=0)
            return each
        every = [answers(folds) for folds in groupings]
        for view in every[0]:
            rows = [per_clip(e[view], y, who, clips) for e in every]
            right = [float((p.argmax(1) == t).mean()) for p, t, _ in rows]
            ranges = [person_interval(p.argmax(1) == t, w) for p, t, w in rows]
            scores[f"{view}, {way}"] = {
                "clips": round(float(np.mean(right)), 4), "lowest": round(min(right), 4), "highest": round(max(right), 4),
                "range_95": [round(float(v), 4) for v in np.mean(ranges, axis=0)],
                "macro_f1": round(float(np.mean([f1_score(t, p.argmax(1), average="macro", zero_division=0) for p, t, _ in rows])), 4),
                "single_frames": round(float(np.mean([(e[view].argmax(1) == y).mean() for e in every])), 4),
                "surest_half": surest(rows, 0.5), "surest_30_percent": surest(rows, 0.3),
                "right_in_first_two": round(float(np.mean([(np.argsort(p, 1)[:, -2:] == t[:, None]).any(1).mean() for p, t, _ in rows])), 4)}
    rng, X = np.random.default_rng(0), from_average(features["Visible"], who, clips)
    chance = []
    for n in range(shuffles):
        fake = shuffled(y, who, clips, rng)
        p, t, _ = per_clip(predict(X, fake, clips, groupings[n % redraws]), fake, who, clips)
        chance.append(float((p.argmax(1) == t).mean()))
    _, t, _ = per_clip(np.zeros((len(y), 1)), y, who, clips)
    return {"split": "by person", "frames": len(y), "clips": len(t), "people": len(set(who)), "emotions": list(emotions),
            "groupings": redraws, "always_guessing_the_most_common": round(float(np.bincount(t).max() / len(t)), 4),
            "scores": scores, "shuffled_emotions": round(float(np.mean(chance)), 4)}


def evaluate_feelings(features: dict, pairs, emotions, k: int = 5, redraws: int = 10) -> dict:
    """The same test with three broad feelings. Surprise is left out: it can be good or bad."""
    names = [f for f in FEELINGS if any(e in emotions for e in FEELINGS[f])]
    group = {emotions.index(e): i for i, f in enumerate(names) for e in FEELINGS[f] if e in emotions}
    keep = np.array([p.label in group for p in pairs])
    y = np.array([group[p.label] for p in pairs if p.label in group])
    everyone, every_clip = (np.array([getattr(p, a) for p in pairs]) for a in ("person", "clip"))
    who, clips = everyone[keep], every_clip[keep]
    out = {}
    for way in ("no comparison", "person's average"):
        # The average includes the surprise clips: in use, nobody could tell the system which those are
        ready = [(X if way == "no comparison" else from_average(X, everyone, every_clip))[keep] for X in features.values()]
        rows = []
        for seed in range(redraws):
            folds = list(folds_by_clip(y, who, clips, k, seed))
            rows.append(per_clip(np.mean([predict(X, y, clips, folds) for X in ready], axis=0), y, who, clips))
        right = [float((p.argmax(1) == t).mean()) for p, t, _ in rows]
        out[way] = {"clips": round(float(np.mean(right)), 4), "lowest": round(min(right), 4), "highest": round(max(right), 4),
                    "range_95": [round(float(v), 4) for v in np.mean([person_interval(p.argmax(1) == t, w) for p, t, w in rows], axis=0)],
                    "balanced": round(float(np.mean([recall_score(t, p.argmax(1), average="macro", zero_division=0) for p, t, _ in rows])), 4)}
    t = rows[0][1]
    return {"feelings": names, "clips": len(t), "always_guessing_the_most_common": round(float(np.bincount(t).max() / len(t)), 4), "scores": out}


def surest(rows, share: float) -> float:
    """How often it is right on the share of clips it is most sure about."""
    out = []
    for p, t, _ in rows:
        sure = p.max(1)
        out.append(float((p.argmax(1) == t)[sure >= np.quantile(sure, 1 - share)].mean()))
    return round(float(np.mean(out)), 4)


class LiveEmotion:
    """Used by the app for ordinary photos and webcams. Judges one picture at a time."""

    def __init__(self):
        self.net = EmotionNet(NET_PATH)
        self.emotions, self.head = joblib.load(HEAD_PATH)

    @staticmethod
    def ready() -> bool:
        return NET_PATH.exists() and HEAD_PATH.exists()

    @staticmethod
    def save(weights: Path, X: np.ndarray, y: np.ndarray, clips: np.ndarray, emotions) -> None:
        C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if Path(weights).resolve() != NET_PATH.resolve():
            shutil.copy2(weights, NET_PATH)
        joblib.dump((list(emotions), fit(X, y, clips)), HEAD_PATH)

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
    results["broad_feelings"] = evaluate_feelings(features, pairs, emotions)
    (C.OUTPUT_DIR / "emotion_net_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, s in results["scores"].items():
        low, high = s["range_95"]
        print(f"  {name:<36} clips {s['clips']:.1%}  (95% range {low:.0%} to {high:.0%})  macro F1 {s['macro_f1']:.1%}"
              f"  single frames {s['single_frames']:.1%}")
    print(f"  {'Emotions shuffled within each person':<36} clips {results['shuffled_emotions']:.1%}")
    for way, s in results["broad_feelings"]["scores"].items():
        print(f"  {'Positive, negative or neutral, ' + way:<48} clips {s['clips']:.1%}  balanced {s['balanced']:.1%}")
    # The app's model learns from everyone. The scores above never come from it.
    LiveEmotion.save(args.weights, features["Visible"], np.array([p.label for p in pairs]),
                     np.array([p.clip for p in pairs]), emotions)
    print(f"  Saved for the live app in {C.MODEL_DIR}")
