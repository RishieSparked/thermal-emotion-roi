#!/usr/bin/env python3
"""
models/fusion.py
================
Joins the visible and the thermal picture of one moment.

Each of the six face regions is described separately in each picture (LBP, HOG and
intensity statistics), which gives twelve descriptions per moment. A soft-attention
layer learns how much each one should count, and a classifier reads the weighted sum.

    python models/fusion.py --visible my_dataset/visual --thermal my_dataset/thermal_sorted

Every score is on people who were left out of training.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C
from core.dataset import folds_by_person
from core.pairs import load_pairs

VIEWS = ("visible", "thermal")
N_REGIONS = len(C.ROI_ORDER)
MODEL_PATH = C.MODEL_DIR / "fusion.pkl"


# ── Descriptions ─────────────────────────────────────────────────────────────

def describe(prep, aligned: np.ndarray) -> np.ndarray:
    """(regions, features) for one aligned face."""
    enhanced = prep.roi_extractor.extract_enhanced(aligned)
    stats = prep.roi_extractor.thermal_stats(prep.roi_extractor.extract_grey(aligned))
    return np.stack([
        np.concatenate([prep.feature_extractor.extract_one_roi(enhanced[r]), list(stats[r].values())])
        for r in C.ROI_ORDER]).astype(np.float32)


def describe_pairs(pairs) -> np.ndarray:
    """(pairs, views, regions, features)"""
    from core.preprocess import FacePreprocessor
    prep, out = FacePreprocessor(), []
    for n, p in enumerate(pairs, 1):
        faces = [prep.face_from_file(p.visible), prep.face_from_file(p.thermal)]
        if any(f is None for f in faces):
            raise ValueError(f"Could not read {p.visible} or {p.thermal}")
        out.append(np.stack([describe(prep, f) for f in faces]))
        if n % 200 == 0:
            print(f"  described {n}/{len(pairs)}", flush=True)
    return np.stack(out)


def cnn_describe_pairs(pairs, weights: str = "DEFAULT") -> Optional[np.ndarray]:
    """
    (pairs, views, regions + whole face, 1280) from EfficientNet-B0 trained on ImageNet.
    None if its weights cannot be downloaded. The network itself is not trained further:
    there are far too few people here for that.
    """
    import cv2
    import torchvision
    from core.preprocess import FacePreprocessor
    try:
        net = torchvision.models.efficientnet_b0(weights=weights).eval()
    except Exception as error:
        print(f"  CNN features skipped, the weights could not be loaded: {error}")
        return None
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    prep, out = FacePreprocessor(), []
    for p in pairs:
        views = []
        for path in (p.visible, p.thermal):
            face = prep.face_from_file(path)
            regions = prep.roi_extractor.extract(face)
            stack = np.stack([cv2.resize(i, (112, 112))[:, :, ::-1] for i in [regions[r] for r in C.ROI_ORDER] + [face]])
            x = torch.from_numpy(((stack / 255 - mean) / std).astype(np.float32)).permute(0, 3, 1, 2)
            with torch.no_grad():
                views.append(net.avgpool(net.features(x)).flatten(1).numpy())
        out.append(np.stack(views))
    return np.stack(out)


class Shrink:
    """Standardise, keep the strongest patterns, and leave their relative strength as it is."""

    def fit(self, X):
        self.steps = make_pipeline(StandardScaler(), PCA(min(C.FUSION_PCA, len(X) - 1), random_state=0)).fit(X)
        self.size = float(np.sqrt(self.steps[-1].explained_variance_.mean())) + 1e-6
        return self

    def transform(self, X):
        return self.steps.transform(X) / self.size


class Tokens:
    """Shrinks each region's description. Learned from the training people only."""

    def fit(self, X: np.ndarray) -> "Tokens":
        self.steps = [[Shrink().fit(X[:, v, r])
                       for r in range(X.shape[2])] for v in range(X.shape[1])]
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.stack([np.stack([s.transform(X[:, v, r]) for r, s in enumerate(row)], 1)
                         for v, row in enumerate(self.steps)], 1).astype(np.float32)


# ── Attention ────────────────────────────────────────────────────────────────

class AttentionFusion(nn.Module):
    """energy = w . tanh(W F + b),  weight = softmax(energy),  output = sum(weight * F)"""

    def __init__(self, tokens: int, size: int, classes: int):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(tokens, size, C.FUSION_HIDDEN) * size ** -0.5)
        self.place = nn.Parameter(torch.zeros(tokens, C.FUSION_HIDDEN))
        self.score = nn.Sequential(nn.Linear(C.FUSION_HIDDEN, C.FUSION_HIDDEN), nn.Tanh(),
                                   nn.Linear(C.FUSION_HIDDEN, 1, bias=False))
        self.drop = nn.Dropout(C.FUSION_DROPOUT)
        self.out = nn.Linear(C.FUSION_HIDDEN, classes)

    def forward(self, x):
        h = torch.relu(torch.einsum("bti,tio->bto", x, self.embed) + self.place)
        weight = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return self.out(self.drop((weight.unsqueeze(-1) * h).sum(1))), weight


class AttentionClassifier:
    """A few small networks, averaged. Trained for a fixed time, so no test data is used to stop."""

    def __init__(self, classes: int):
        self.classes = classes

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AttentionClassifier":
        x, t = torch.from_numpy(X), torch.from_numpy(np.asarray(y)).long()
        count = torch.bincount(t, minlength=self.classes).float().clamp(min=1)
        loss_of = nn.CrossEntropyLoss(weight=count.sum() / (self.classes * count), label_smoothing=0.1)
        self.nets = []
        for seed in range(C.FUSION_SEEDS):
            torch.manual_seed(seed)
            net = AttentionFusion(X.shape[1], X.shape[2], self.classes)
            opt = torch.optim.AdamW(net.parameters(), lr=C.FUSION_LR, weight_decay=0.05)
            for _ in range(C.FUSION_EPOCHS):
                for batch in torch.randperm(len(x)).split(64):
                    opt.zero_grad()
                    loss_of(net(x[batch])[0], t[batch]).backward()
                    opt.step()
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def _run(self, X):
        out = [net(torch.from_numpy(X)) for net in self.nets]
        return (torch.stack([torch.softmax(o, 1) for o, _ in out]).mean(0).numpy(),
                torch.stack([w for _, w in out]).mean(0).numpy())

    def predict_proba(self, X):
        return self._run(X)[0]

    def attention(self, X):
        """How much each region of each picture counted, adding up to 1 per moment."""
        return self._run(X)[1]


def svm(probability=False):
    return SVC(C=C.SVM_C, kernel="rbf", class_weight="balanced", probability=probability, random_state=42)


def forest():
    return RandomForestClassifier(C.RF_TREES, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1)


def flat(T):
    return T.reshape(len(T), -1)


# ── Scoring ──────────────────────────────────────────────────────────────────

def person_interval(right: np.ndarray, who: np.ndarray, rounds: int = 2000) -> List[float]:
    """95% range of the accuracy, found by drawing people, not images, again and again."""
    names = np.unique(who)
    hits = np.array([right[who == n].sum() for n in names])
    size = np.array([(who == n).sum() for n in names])
    pick = np.random.default_rng(0).integers(0, len(names), (rounds, len(names)))
    return [round(float(v), 4) for v in np.percentile(hits[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])]


def score(y, proba, who, clips) -> Dict:
    pred = proba.argmax(1)
    names = np.unique(clips)
    votes = np.array([proba[clips == n].mean(0).argmax() for n in names])
    truth = np.array([y[clips == n][0] for n in names])
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "range_95": person_interval(pred == y, who),
            "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
            "clip_accuracy": round(float((votes == truth).mean()), 4)}


def compare(X: np.ndarray, pairs, emotions: Sequence[str], k: int = 5, deep: Optional[np.ndarray] = None) -> Dict:
    """Tests every version on the same left-out people."""
    y = np.array([p.label for p in pairs])
    who = np.array([p.person for p in pairs])
    clips = np.array([p.clip for p in pairs])
    n, classes = len(y), len(emotions)
    five = [i for i, r in enumerate(C.ROI_ORDER) if r != "perioral"]
    proba = {name: np.zeros((n, classes)) for name in (
        "Visible only", "Thermal only", "Fusion, no attention",
        "Fusion + attention, 5 regions", "Fusion + attention, 6 regions", "Fusion + attention + SVM + RF")}
    if deep is not None:
        proba["Fusion + attention + CNN features"] = np.zeros((n, classes))
    weights = np.zeros((n, 2 * N_REGIONS))

    for fold, (train, test) in enumerate(folds_by_person(pairs, k), 1):
        missing = set(range(classes)) - set(y[train])
        assert not missing, f"round {fold} has no training images for {missing}"
        tokens = Tokens().fit(X[train])
        a, b = tokens(X[train]), tokens(X[test])
        one = np.eye(classes)

        def vote(model, tr, te):      # full weight on the predicted emotion
            return one[model.fit(flat(tr), y[train]).predict(flat(te))]

        proba["Visible only"][test] = vote(svm(), a[:, 0], b[:, 0])
        proba["Thermal only"][test] = vote(svm(), a[:, 1], b[:, 1])
        proba["Fusion, no attention"][test] = vote(svm(), a, b)
        join = lambda t: t.reshape(len(t), -1, t.shape[-1])
        small = AttentionClassifier(classes).fit(join(a[:, :, five]), y[train])
        proba["Fusion + attention, 5 regions"][test] = small.predict_proba(join(b[:, :, five]))
        net = AttentionClassifier(classes).fit(join(a), y[train])
        p, weights[test] = net._run(join(b))
        proba["Fusion + attention, 6 regions"][test] = p
        rf = forest().fit(flat(a), y[train]).predict_proba(flat(b))
        sv = svm(True).fit(flat(a), y[train]).predict_proba(flat(b))
        proba["Fusion + attention + SVM + RF"][test] = (p + rf + sv) / 3
        if deep is not None:
            more = Tokens().fit(deep[train])
            c, d = (np.concatenate([join(h), join(more(deep[i]))], 1) for h, i in ((a, train), (b, test)))
            proba["Fusion + attention + CNN features"][test] = AttentionClassifier(classes).fit(c, y[train]).predict_proba(d)
        print(f"  round {fold}: trained on {len(set(who[train]))} people, tested on {len(set(who[test]))}", flush=True)

    best_guess = np.bincount(y).max() / n
    main = proba["Fusion + attention, 6 regions"].argmax(1)
    return {
        "split": "by person", "images": n, "people": len(set(who)), "clips": len(set(clips)),
        "emotions": list(emotions), "always_guessing_the_most_common": round(float(best_guess), 4),
        "scores": {name: score(y, p, who, clips) for name, p in proba.items()},
        "confusion": confusion_matrix(y, main, labels=range(classes)).tolist(),
        "attention": {v: {r: round(float(w), 4) for r, w in zip(C.ROI_ORDER, row)}
                      for v, row in zip(VIEWS, weights.mean(0).reshape(2, -1))},
    }


def size_giveaway(pairs, k: int = 5) -> Dict[str, float]:
    """
    How well the emotion can be guessed from the width and height of the image files
    alone. Far above the most common emotion means the dataset gives answers away.
    """
    import cv2
    from sklearn.tree import DecisionTreeClassifier
    y = np.array([p.label for p in pairs])
    out = {}
    for i, view in enumerate(VIEWS):
        size = np.array([cv2.imread(str(p[i])).shape[:2] for p in pairs])
        right = np.zeros(len(y), bool)
        for train, test in folds_by_person(pairs, k):
            right[test] = DecisionTreeClassifier(random_state=0).fit(size[train], y[train]).predict(size[test]) == y[test]
        out[view] = round(float(right.mean()), 4)
    return out


def random_split_score(X, pairs, k: int = 5) -> float:
    """
    The same fusion SVM with frames divided at random. Frames of one clip then land on
    both sides, so the score is too high. It is kept only to show how much.
    """
    from sklearn.model_selection import StratifiedKFold
    y = np.array([p.label for p in pairs])
    right = np.zeros(len(y), bool)
    for train, test in StratifiedKFold(k, shuffle=True, random_state=42).split(X, y):
        tokens = Tokens().fit(X[train])
        right[test] = svm().fit(flat(tokens(X[train])), y[train]).predict(flat(tokens(X[test]))) == y[test]
    return round(float(right.mean()), 4)


def draw(results: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    grid = np.array(results["confusion"], float)
    share = grid / grid.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(share, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=ax,
                xticklabels=results["emotions"], yticklabels=results["emotions"])
    ax.set(xlabel="Predicted emotion", ylabel="True emotion", title="Fusion + attention, on people not seen in training")
    fig.tight_layout()
    fig.savefig(C.OUTPUT_DIR / "fusion_confusion_matrix.png", dpi=150)
    plt.close(fig)

    names = [r.replace("_", " ") for r in C.ROI_ORDER]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    at = np.arange(len(names))
    for i, (view, colour) in enumerate(zip(VIEWS, ("#4c78a8", "#e4572e"))):
        ax.barh(at + (i - 0.5) * 0.38, list(results["attention"][view].values()), 0.36, label=view, color=colour)
    ax.set_yticks(at, names)
    ax.invert_yaxis()
    ax.set(xlabel="Average attention weight", title="Which regions the model relied on")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.OUTPUT_DIR / "fusion_attention.png", dpi=150)
    plt.close(fig)


# ── The model used by the app ────────────────────────────────────────────────

class FusionModel:
    """Trained on everyone. Scores for it come from compare(), never from this model."""

    def fit(self, X, y, emotions) -> "FusionModel":
        self.emotions, self.regions = list(emotions), list(C.ROI_ORDER)
        self.tokens = Tokens().fit(X)
        T = self.tokens(X)
        self.net = AttentionClassifier(len(emotions)).fit(T.reshape(len(T), -1, T.shape[-1]), y)
        self.rf, self.svm = forest().fit(flat(T), y), svm(True).fit(flat(T), y)
        self.rf.n_jobs = 1
        return self

    def predict(self, X: np.ndarray) -> Dict[str, float]:
        """X: (views, regions, features) of one moment."""
        T = self.tokens(X[None])
        p = (self.net.predict_proba(T.reshape(1, -1, T.shape[-1]))
             + self.rf.predict_proba(flat(T)) + self.svm.predict_proba(flat(T)))[0] / 3
        out = {e: 0.0 for e in C.EMOTIONS}
        out.update({e: float(v) for e, v in zip(self.emotions, p)})
        return out

    def save(self, path=MODEL_PATH):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=MODEL_PATH) -> "FusionModel":
        model = joblib.load(path)
        if model.regions != list(C.ROI_ORDER):
            raise ValueError("This model was trained with other face regions. Train it again.")
        return model


def train(visible, thermal, folds: int = 5) -> Dict:
    pairs, emotions = load_pairs(visible, thermal)
    X = describe_pairs(pairs)
    print(f"\n--- Fusion: {folds} rounds, each tested on people left out of training ---")
    results = compare(X, pairs, emotions, folds, cnn_describe_pairs(pairs))
    results["wrong_random_split"] = random_split_score(X, pairs, folds)
    results["from_image_size_alone"] = size_giveaway(pairs, folds)
    (C.OUTPUT_DIR / "fusion_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    draw(results)
    for name, s in results["scores"].items():
        low, high = s["range_95"]
        print(f"  {name:<42} {s['accuracy']:.1%}  (95% range {low:.0%} to {high:.0%})  macro F1 {s['macro_f1']:.1%}")
    print(f"  {'Always guessing the most common emotion':<42} {results['always_guessing_the_most_common']:.1%}")
    for view, value in results["from_image_size_alone"].items():
        print(f"  {'Guessing from the ' + view + ' image size alone':<42} {value:.1%}")
    print(f"  {'Same fusion SVM, frames split at random':<42} {results['wrong_random_split']:.1%}   (too high: same people in both sets)")
    # Under its module name, so the app can open the saved file
    import models.fusion as app
    app.FusionModel().fit(X, np.array([p.label for p in pairs]), emotions).save()
    print(f" Model trained on everyone, saved to {MODEL_PATH}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and score visible + thermal fusion")
    parser.add_argument("--visible", type=Path, required=True)
    parser.add_argument("--thermal", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    train(args.visible, args.thermal, args.folds)
