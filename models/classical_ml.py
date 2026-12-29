#!/usr/bin/env python3
"""
models/classical_ml.py
======================
Extracts LBP & HOG feature vectors from organized thermal folders and trains
Classical Machine Learning models (SVM & Random Forest). Contains both 
the training execution runtime and the pipeline inference wrappers.
"""

import argparse
import json
import sys
import pickle
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import joblib

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C
from core.dataset import folds_by_person, load_samples

# ==============================================================================
# SECTION 1: PIPELINE INFERENCE WRAPPERS (Required by pipeline.py)
# ==============================================================================

class SVMEmotionClassifier:
    """Inference wrapper for SVM classifier used by pipeline.py"""
    def __init__(self):
        self.model = None
        self.is_fitted = False

    def load(self, model_path: str):
        """Loads serialized SVM weights."""
        path = Path(model_path)
        if path.exists():
            try:
                self.model = joblib.load(path)
                self.is_fitted = True
                print(f"[SVM] Loaded model successfully from: {model_path}")
            except Exception as e:
                try:
                    with open(path, "rb") as f:
                        self.model = pickle.load(f)
                    self.is_fitted = True
                    print(f"[SVM] Loaded model via pickle from: {model_path}")
                except Exception as ex:
                    print(f"[SVM Error] Failed to load serialized model: {ex}")
                    self.is_fitted = False
        else:
            print(f"[SVM Warning] Model path not found: {model_path}")
            self.is_fitted = False

    def predict_proba(self, feat_vec: np.ndarray) -> Dict[str, float]:
        """Returns predicted emotion probabilities matching C.EMOTIONS case-sensitively."""
        emotions_list = C.EMOTIONS
        if not self.is_fitted or self.model is None:
            return {e: 1.0 / len(emotions_list) for e in emotions_list}
        
        feat_vec = feat_vec.reshape(1, -1)
        try:
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(feat_vec)[0]
                classes = self.model.classes_
                probs_dict = {e: 0.0 for e in emotions_list}
                for c_idx, p in zip(classes, probs):
                    if isinstance(c_idx, (int, np.integer)):
                        emotion_name = emotions_list[c_idx]
                    else:
                        emotion_name = str(c_idx).lower()
                    if emotion_name in probs_dict:
                        probs_dict[emotion_name] = float(p)
                return probs_dict
            else:
                pred = self.model.predict(feat_vec)[0]
                pred_name = emotions_list[pred] if isinstance(pred, (int, np.integer)) else str(pred).lower()
                return {e: 1.0 if e == pred_name else 0.0 for e in emotions_list}
        except Exception as e:
            print(f"[SVM Prediction Error] {e}")
            return {e: 1.0 / len(emotions_list) for e in emotions_list}


class RFEmotionClassifier:
    """Inference wrapper for Random Forest classifier used by pipeline.py"""
    def __init__(self):
        self.model = None
        self.is_fitted = False

    def load(self, model_path: str):
        """Loads serialized Random Forest weights."""
        path = Path(model_path)
        if path.exists():
            try:
                self.model = joblib.load(path)
                self.is_fitted = True
                print(f"[RF] Loaded model successfully from: {model_path}")
            except Exception as e:
                try:
                    with open(path, "rb") as f:
                        self.model = pickle.load(f)
                    self.is_fitted = True
                    print(f"[RF] Loaded model via pickle from: {model_path}")
                except Exception as ex:
                    print(f"[RF Error] Failed to load serialized model: {ex}")
                    self.is_fitted = False
        else:
            print(f"[RF Warning] Model path not found: {model_path}")
            self.is_fitted = False

    def predict_proba(self, feat_vec: np.ndarray) -> Dict[str, float]:
        """Returns predicted emotion probabilities matching C.EMOTIONS case-sensitively."""
        emotions_list = C.EMOTIONS
        if not self.is_fitted or self.model is None:
            return {e: 1.0 / len(emotions_list) for e in emotions_list}
        
        feat_vec = feat_vec.reshape(1, -1)
        try:
            probs = self.model.predict_proba(feat_vec)[0]
            classes = self.model.classes_
            probs_dict = {e: 0.0 for e in emotions_list}
            for c_idx, p in zip(classes, probs):
                if isinstance(c_idx, (int, np.integer)):
                    emotion_name = emotions_list[c_idx]
                else:
                    emotion_name = str(c_idx).lower()
                if emotion_name in probs_dict:
                    probs_dict[emotion_name] = float(p)
            return probs_dict
        except Exception as e:
            print(f"[RF Prediction Error] {e}")
            return {e: 1.0 / len(emotions_list) for e in emotions_list}


# ==============================================================================
# SECTION 2: TRAINING
# ==============================================================================
class ClassicalTrainer:
    """Scores each model on people it has never seen, then trains it on everyone."""

    def __init__(self):
        from core.preprocess import FacePreprocessor
        self.prep = FacePreprocessor()

    def load_dataset(self, train_dir: Path, max_per_cls: Optional[int] = None):
        X, kept = [], []
        samples = load_samples(train_dir, max_per_cls)
        for n, sample in enumerate(samples, 1):
            face = self.prep.face_from_file(sample.path)
            if face is None:
                print(f" [Skip] Could not read {sample.path.name}")
                continue
            X.append(self.prep.features(face))
            kept.append(sample)
            if n % 200 == 0:
                print(f"  features: {n}/{len(samples)}")
        return np.array(X), kept

    @staticmethod
    def _model(name: str, probability: bool = False):
        # Probabilities make SVM training several times slower and are only needed in the app
        if name == "svm":
            return SVC(C=C.SVM_C, kernel="rbf", probability=probability, random_state=42)
        return RandomForestClassifier(n_estimators=C.RF_TREES, max_depth=15, random_state=42, n_jobs=-1)

    def train_and_evaluate(self, X, samples, method: str = "both", k: int = 5) -> Dict[str, dict]:
        y = np.array([s.label for s in samples])
        folds = folds_by_person(samples, k)
        results = {}
        for name in (["svm", "rf"] if method == "both" else [method]):
            print(f"\n--- {name.upper()}: {len(folds)} rounds, each tested on people left out of training ---")
            preds = np.full(len(y), -1)
            for train, test in folds:
                preds[test] = self._model(name).fit(X[train], y[train]).predict(X[test])
            results[name] = save_report(name, y, preds)

            final = self._model(name, probability=True).fit(X, y)
            if name == "rf":
                final.n_jobs = 1   # faster for one face at a time
            out = C.MODEL_DIR / f"{name}.pkl"
            joblib.dump(final, out, compress=3)
            print(f" Model trained on everyone, saved to {out}")
        return results


def save_report(name: str, y_true, y_pred) -> dict:
    """Prints the scores and saves a confusion matrix and a .json beside it."""
    labels = sorted(set(int(v) for v in y_true))       # emotions the dataset does not have are not scored
    names = [C.EMOTIONS[i] for i in labels]
    print(classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0))
    scores = {
        "model": name,
        "split": "by person",
        "test_images": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
    }
    (C.OUTPUT_DIR / f"{name}_scores.json").write_text(json.dumps(scores, indent=2))
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=labels), annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names)
    plt.title(f"{name.upper()} on unseen people: {scores['accuracy']:.1%} accuracy")
    plt.ylabel("True emotion")
    plt.xlabel("Predicted emotion")
    plt.tight_layout()
    plt.savefig(C.OUTPUT_DIR / f"{name}_confusion_matrix.png")
    plt.close()
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the SVM and Random Forest")
    parser.add_argument("--train", type=Path, required=True, help="Folder with one subfolder per emotion")
    parser.add_argument("--method", choices=["svm", "rf", "both"], default="both")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max_per_cls", type=int, default=None, help="Use at most this many images per emotion")
    args = parser.parse_args()

    trainer = ClassicalTrainer()
    X, samples = trainer.load_dataset(args.train, args.max_per_cls)
    trainer.train_and_evaluate(X, samples, args.method, args.folds)
