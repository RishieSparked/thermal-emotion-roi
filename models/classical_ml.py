#!/usr/bin/env python3
"""
models/classical_ml.py
======================
Extracts LBP & HOG feature vectors from organized thermal folders and trains
Classical Machine Learning models (SVM & Random Forest). Contains both 
the training execution runtime and the pipeline inference wrappers.
"""

import argparse
import sys
import traceback
import pickle
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# Import pipeline components and configuration
sys.path.append(str(Path(__file__).parent.parent))
import config as C
from core.face_detection import IRFaceDetector
from core.face_alignment import FaceAligner
from core.roi_extraction import ROIExtractor
from core.feature_extraction import FeatureExtractor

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
# SECTION 2: TRAINING FRAMEWORK SUITE (ClassicalTrainer)
# ==============================================================================

class ClassicalTrainer:
    def __init__(self):
        self.detector = IRFaceDetector()
        self.aligner = FaceAligner()
        self.roi_extractor = ROIExtractor()
        self.feature_extractor = FeatureExtractor()
        
    def load_dataset(self, train_dir: Path, max_per_cls: int = None):
        """Walks emotion subfolders, extracts micro-textures, and builds data arrays."""
        X_list, y_list = [], []
        
        print(f"\nScanning dataset directory: {train_dir}")
        for emotion in C.EMOTIONS:
            emotion_path = train_dir / emotion
            if not emotion_path.exists():
                # Fallback for folder casing mismatch (e.g., config is lowercase but folder is uppercase)
                emotion_path = train_dir / emotion.upper()
                if not emotion_path.exists():
                    print(f" Warning: Expected emotion folder missing: '{train_dir / emotion}'")
                    continue
                
            # Grab supported image extensions
            extensions = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"]
            img_paths = []
            for ext in extensions:
                img_paths.extend(list(emotion_path.glob(ext)))
                
            if max_per_cls:
                img_paths = img_paths[:max_per_cls]
                
            print(f"Processing '{emotion}': found {len(img_paths)} files...")
            processed_count = 0
            
            for p in img_paths:
                try:
                    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if img is None:
                        print(f" [Skip] Could not read image matrix: {p.name}")
                        continue
                        
                    # Normalize dynamic bit-depth ranges down to standard 8-bit matrices
                    if img.dtype != np.uint8:
                        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    if img.ndim == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                        
                    # Look for face with adaptive API checks to prevent AttributeError crashes
                    det = None
                    if hasattr(self.detector, 'detect_largest'):
                        det = self.detector.detect_largest(img)
                    elif hasattr(self.detector, 'detect'):
                        det = self.detector.detect(img)
                        if isinstance(det, list) and len(det) > 0:
                            det = det[0] # Grab first detected bounding box metric
                            
                    # FALLBACK ENGINE: If face box isn't found, resize whole image instead of dropping it
                    if det and isinstance(det, dict) and "box" in det:
                        crop = self.detector.crop_face(img, det["box"])
                        aligned = self.aligner.align(crop)
                    else:
                        aligned = cv2.resize(img, (C.ALIGNED_SIZE, C.ALIGNED_SIZE))
                        
                    # Extract region structures and calculate descriptor histograms
                    grey_rois = self.roi_extractor.extract_enhanced(aligned)
                    feat_vec = self.feature_extractor.extract_all_rois(grey_rois)
                    
                    X_list.append(feat_vec)
                    y_list.append(C.EMOTION_IDX[emotion])
                    processed_count += 1
                    
                except Exception as e:
                    print(f"\n❌ ERROR encountered processing file: {p}")
                    traceback.print_exc() # Show exactly what broke where
                    continue
                    
            print(f" Successfully loaded: {processed_count}/{len(img_paths)} from '{emotion}'")
            
        if len(X_list) == 0:
            raise ValueError(f"CRITICAL: Feature matrix is entirely empty. Double check {train_dir} paths.")
            
        return np.array(X_list), np.array(y_list)

    def train_and_evaluate(self, X, y, method="both"):
        """Splits vectors, trains, and saves metrics/models."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        models = {}
        if method in ["svm", "both"]:
            models["svm"] = SVC(C=C.SVM_C, kernel="rbf", probability=True, random_state=42)
        if method in ["rf", "both"]:
            models["rf"] = RandomForestClassifier(n_estimators=C.RF_TREES, max_depth=15, random_state=42)
            
        for name, clf in models.items():
            print(f"\n--- Training {name.upper()} Model Pipeline ---")
            clf.fit(X_train, y_train)
            
            # Predict and evaluate metrics
            preds = clf.predict(X_test)
            print(f"\n[{name.upper()} Performance Report]")
            print(classification_report(y_test, preds, target_names=C.EMOTIONS))
            
            # Export weight vectors to config-defined save directory
            out_weight_path = C.MODEL_DIR / f"{name}.pkl"
            joblib.dump(clf, out_weight_path)
            print(f" Locked production weights target to: {out_weight_path}")
            
            # Save validation matrices
            cm = confusion_matrix(y_test, preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=C.EMOTIONS, yticklabels=C.EMOTIONS)
            plt.title(f"{name.upper()} Confusion Matrix Metrics")
            plt.ylabel("True Emotional State")
            plt.xlabel("Ensemble Predicted Label")
            plt.tight_layout()
            plt.savefig(C.OUTPUT_DIR / f"{name}_confusion_matrix.png")
            plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IR Multimodal Classical Training Framework Suite")
    parser.add_argument("--train", type=str, required=True, help="Base path to your thermal sorted directories")
    parser.add_argument("--method", type=str, choices=["svm", "rf", "both"], default="both")
    parser.add_argument("--max_per_cls", type=int, default=None, help="Caps images processed per class folder")
    args = parser.parse_args()
    
    trainer = ClassicalTrainer()
    try:
        X, y = trainer.load_dataset(Path(args.train), args.max_per_cls)
        trainer.train_and_evaluate(X, y, args.method)
        print("\n All training passes completed beautifully!")
    except Exception as final_err:
        print(f"\n Training sequence terminated prematurely due to error: {final_err}")