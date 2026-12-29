#!/usr/bin/env python3
"""
pipeline.py
===========
Human Monitoring System: emotion recognition and fatigue analysis in 12 stages

     1  Read the picture, and turn false-colour thermal images back into heat
     2  Find the face (YOLOv8, or the warm outline in thermal images)
     3  Find 468 face points (MediaPipe Face Mesh)
     4  Align the face
     5  Bring every face to the same detail and enhance it
     6  Cut out six regions
     7  Measure each region's heat, and compare the regions
     8  LBP texture features
     9  HOG shape features
    10  Recognise the emotion (SVM, Random Forest, CNN)
    11  Score fatigue and drowsiness
    12  Follow the session and write the report

With --private, no picture of a face is written to disk, only numbers.
"""

import os
import sys
import cv2
import time
import argparse
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Imports ──────────────────────────────────────────────────────────────────
from config import (
    EMOTIONS,
    ROI_COLORS,
    ROI_ORDER,
    OUTPUT_DIR,
    MODEL_DIR,
    YOLO_WEIGHTS,
    ALIGNED_SIZE,
    COG_THRESHOLD,
    PHY_THRESHOLD,
    COGNITIVE_WEIGHTS,
    PHYSICAL_WEIGHTS,
    ALERTNESS_WEIGHTS,
)

import config as C

from core.face_detection    import IRFaceDetector, process_image as detect_image
from core.face_alignment    import FaceAligner, FaceLandmarkExtractor
from core.roi_extraction    import ROIExtractor, ThermalPreprocessor
from core.feature_extraction import FeatureExtractor
from core.preprocess        import FacePreprocessor

from models.cnn_models    import build_model, IREmotionModel, ARCH_REGISTRY
from models.classical_ml  import SVMEmotionClassifier, RFEmotionClassifier

from analysis.drowsiness import DrowsinessTracker
from core.thermal import is_false_colour
from analysis.fatigue import FatigueScorer, SessionAnalyser, FrameResult


# ─────────────────────────────────────────────────────────────────────────────
#  HUD overlay
# ─────────────────────────────────────────────────────────────────────────────

STATE_BGR = {
    "ALERT":    ( 39, 174,  96),
    "MILD":     ( 18, 156, 243),
    "MODERATE": ( 34, 126, 230),
    "SEVERE":   ( 60,  76, 231),
}

def draw_hud(
    frame:   np.ndarray,
    result:  FrameResult,
    box:     Tuple[int, int, int, int],
) -> np.ndarray:
    """Draw fatigue HUD overlay on frame."""
    x1, y1, x2, y2 = box
    sc = STATE_BGR.get(result.fatigue_state, (200, 200, 200))

    # Face box
    cv2.rectangle(frame, (x1, y1), (x2, y2), sc, 2)

    # State badge
    badge = f"[{result.fatigue_state}]"
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(frame, (x1, y1 - bh - 8), (x1 + bw + 4, y1), sc, -1)
    cv2.putText(frame, badge, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

    # Emotion label below box
    emo_lbl = f"{result.top_emotion}  {result.top_emotion_conf:.0%}"
    cv2.putText(frame, emo_lbl, (x1, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, sc, 1, cv2.LINE_AA)

    # Fatigue gauges (right side of frame)
    h, w = frame.shape[:2]
    gx, gy = w - 158, 12
    for i, (label, val, col) in enumerate([
        ("COG", result.cognitive_score,  (230, 100,  70)),
        ("PHY", result.physical_score,   ( 70, 100, 230)),
        ("ALT", result.alertness_score,  ( 70, 200, 100)),
    ]):
        by = gy + i * 30
        cv2.rectangle(frame, (gx, by), (gx + 140, by + 20), (30, 30, 30), -1)
        fw = int(140 * val)
        cv2.rectangle(frame, (gx, by), (gx + fw, by + 20), col, -1)
        cv2.putText(frame, f"{label} {val:.2f}", (gx + 4, by + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    if result.drowsiness is not None:
        cv2.putText(frame, f"Drowsy: {result.drowsiness:.2f}", (gx, gy + 114),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    # Dominant fatigue
    cv2.putText(frame, f"Fatigue: {result.dominant_fatigue}",
                (gx, gy + 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    # Intervention warning
    if result.intervention_flag:
        cv2.rectangle(frame, (0, h - 32), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "  ⚠  INTERVENTION REQUIRED  ⚠",
                    (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

    # Thermal bonus annotation
    if result.thermal_bonus_cog > 0 or result.thermal_bonus_phy > 0:
        cv2.putText(
            frame,
            f"IR boost  cog+{result.thermal_bonus_cog:.2f}  phy+{result.thermal_bonus_phy:.2f}",
            (10, h - 38 if not result.intervention_flag else h - 58),
            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 200, 255), 1, cv2.LINE_AA,
        )

    return frame


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-stage debug mosaic helpers
# ─────────────────────────────────────────────────────────────────────────────

DEBUG_PANEL = 256
DEBUG_BAR_W = 340
DEBUG_GAP   = 8
EMO_COLORS = {
    "neutral":  (200, 200, 200),
    "happy":    (60, 220, 60),
    "sad":      (230, 140, 40),
    "angry":    (50, 50, 230),
    "fear":     (200, 60, 200),
    "disgust":  (40, 180, 180),
    "surprise": (0, 215, 255),
}


def _fit_into(img: Optional[np.ndarray], size: int = DEBUG_PANEL) -> np.ndarray:
    """Resize (letterboxed, keep aspect) into a size x size BGR panel."""
    if img is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _label_panel(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (25, 25, 25), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_emotion_bars(probs: Dict[str, float], width: int = DEBUG_BAR_W,
                        height: int = DEBUG_PANEL) -> np.ndarray:
    panel = np.full((height, width, 3), (18, 18, 18), dtype=np.uint8)
    emotions = C.EMOTIONS
    n = len(emotions)
    row_h = (height - 30) // n
    max_bar_w = width - 120
    top_emotion = max(probs, key=probs.get) if probs else None

    for i, e in enumerate(emotions):
        p = probs.get(e, 0.0)
        y = 26 + i * row_h
        color = EMO_COLORS.get(e, (180, 180, 180))
        bold = 2 if e == top_emotion else 1
        cv2.putText(panel, e, (6, y + row_h // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, bold, cv2.LINE_AA)
        bar_len = int(p * max_bar_w)
        cv2.rectangle(panel, (90, y + 4), (90 + max_bar_w, y + row_h - 6),
                      (45, 45, 45), -1)
        cv2.rectangle(panel, (90, y + 4), (90 + bar_len, y + row_h - 6),
                      color, -1)
        cv2.putText(panel, f"{p*100:4.1f}%", (90 + max_bar_w + 6, y + row_h // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
    return panel


def _hstack_padded(a: np.ndarray, b: np.ndarray, gap: int = DEBUG_GAP) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    return np.hstack([a, np.zeros((h, gap, 3), np.uint8), b])


# ─────────────────────────────────────────────────────────────────────────────
#  Main Pipeline Class
# ─────────────────────────────────────────────────────────────────────────────

class HumanMonitorPipeline:
    def __init__(
        self,
        yolo_weights: str  = C.YOLO_WEIGHTS,
        cnn_arch:     str  = "ResNet18",
        cnn_weights:  Optional[str] = None,
        svm_path:     Optional[str] = None,
        rf_path:      Optional[str] = None,
        classifier:   str  = "ensemble",
        patient_id:   str  = "P001",
        private:      bool = False,
    ):
        self.private = private             # keep numbers only, never a picture
        self.classifier = classifier
        self.boxes: List[Tuple[int, int, int, int]] = []   # one per result of the last frame

        print("\n" + "─" * 55)
        print("  IR Human Monitoring Pipeline  — Initialising Execution Order")
        print("─" * 55)

        # Stage 1: Detection
        self.detector = IRFaceDetector(yolo_weights)

        # Stage 2: Alignment
        self.aligner  = FaceAligner()
        self.landmark_ex = FaceLandmarkExtractor(static_image_mode=False)

        # Stage 3: ROI Extraction
        self.roi_ex = ROIExtractor()

        # Stage 4: Feature Extraction
        self.feat_ex  = FeatureExtractor()

        self.prep = FacePreprocessor(self.detector, self.aligner, self.roi_ex, self.feat_ex)

        # Stage 5: Loading ML Classifiers
        print(f"[Pipeline] Loading CNN Architecture: {cnn_arch}")
        # An untrained network would only add noise, so it is used once trained weights exist
        self.cnn = None
        resolved_cnn = Path(cnn_weights or C.MODEL_DIR / f"{cnn_arch}.pt")
        if resolved_cnn.exists():
            self.cnn = build_model(cnn_arch, pretrained=False).load_weights(str(resolved_cnn))
        else:
            print(f"[Pipeline] No trained CNN at {resolved_cnn}")

        self.svm = SVMEmotionClassifier()
        resolved_svm = svm_path or (C.MODEL_DIR / "svm.pkl")
        if resolved_svm and Path(resolved_svm).exists():
            self.svm.load(str(resolved_svm))

        self.rf = RFEmotionClassifier()
        resolved_rf = rf_path or (C.MODEL_DIR / "rf.pkl")
        if resolved_rf and Path(resolved_rf).exists():
            self.rf.load(str(resolved_rf))

        # Trained on emotion photos, so it is used for ordinary pictures only
        from models.emotion_net import LiveEmotion
        self.emotion_net = LiveEmotion() if classifier == "ensemble" and LiveEmotion.ready() else None

        if self.emotion_net is None and self.cnn is None and not self.svm.is_fitted and not self.rf.is_fitted:
            print("[Pipeline] WARNING: no trained models found. Every emotion will score the same.")

        # Fatigue Scoring & Analytics tracking
        self.scorer  = FatigueScorer()
        self.drowsy  = DrowsinessTracker()
        self.follow_drowsiness = False     # needs a stream of frames, so video and webcam turn it on
        self.session = SessionAnalyser(patient_id=patient_id)

        print(f"[Pipeline] Active Mode : {classifier}")
        print("─" * 55 + "\n")

    def process_frame(
        self,
        frame:    np.ndarray,
        frame_id: int  = 0,
        save_vis: bool = False,
        prefix:   str  = "frame",
    ) -> List[FrameResult]:
        """Runs full integrated sequence on a frame matrix."""
        save_vis = save_vis and not self.private
        self.boxes = []
        if save_vis:
            C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        results = []
        thermal = is_false_colour(frame)
        # 1-2. Detection and alignment
        for fi, (box, aligned) in enumerate(self.prep.faces(frame)):
            # 3. ROI Extraction & Statistical Capture
            grey_rois  = self.roi_ex.extract_grey(aligned)
            temp_stats = self.roi_ex.thermal_stats(grey_rois)
            therm_diff = self.roi_ex.differential_analysis(temp_stats)

            # 4. Texture Feature Processing (LBP + HOG)
            feat_vec = self.feat_ex.extract_all_rois(self.roi_ex.extract_enhanced(aligned))

            # 5. ML Engine Ensemble Fusion
            probs = self._emotions(None if thermal else self.detector.crop_face(frame, box), aligned, feat_vec)

            # 6. Fatigue Scoring Calculations
            result = self.scorer.score(frame_id, probs, temp_stats, therm_diff)
            if self.follow_drowsiness and fi == 0 and not thermal:
                points = self.landmark_ex.extract(self.detector.crop_face(frame, box))
                if points is not None:
                    result.drowsiness = self.drowsy.update(points)["score"]
            self.session.add(result)
            results.append(result)
            self.boxes.append(box)

            if save_vis:
                tag = f"{prefix}_f{frame_id:05d}_face{fi}"
                roi_vis = self.roi_ex.draw_roi_boxes(aligned, stats=temp_stats)
                cv2.imwrite(str(C.OUTPUT_DIR / f"{tag}_roi.jpg"), roi_vis)
                self.roi_ex.plot_thermal_grid(
                    grey_rois, stats=temp_stats, diff=therm_diff,
                    save_path=str(C.OUTPUT_DIR / f"{tag}_thermal.png"),
                )

        return results

    def _emotions(self, crop: Optional[np.ndarray], aligned: np.ndarray, feat_vec: np.ndarray) -> Dict[str, float]:
        """The emotion network for an ordinary face, the other models for a thermal one."""
        if self.emotion_net is not None and crop is not None and crop.size:
            return self.emotion_net.predict_proba(crop)
        return self._classify(aligned, feat_vec)

    def _classify(
        self,
        aligned:  np.ndarray,
        feat_vec: np.ndarray,
    ) -> Dict[str, float]:
        """Combines CNN + SVM + RF arrays into unified output confidence."""
        preds = []

        if self.classifier in ("cnn", "ensemble") and self.cnn is not None:
            try:
                preds.append(self.cnn.predict_proba(aligned))
            except Exception:
                pass

        if self.classifier in ("svm", "ensemble") and self.svm.is_fitted:
            try:
                preds.append(self.svm.predict_proba(feat_vec))
            except Exception:
                pass

        if self.classifier in ("rf", "ensemble") and self.rf.is_fitted:
            try:
                preds.append(self.rf.predict_proba(feat_vec))
            except Exception:
                pass

        if not preds:
            return {e: 1.0 / C.N_EMOTIONS for e in C.EMOTIONS}

        fused = {e: float(np.mean([p.get(e, 0.0) for p in preds]))
                 for e in C.EMOTIONS}
        total = sum(fused.values()) + 1e-8
        return {e: v / total for e, v in fused.items()}

    def process_pair(self, visible_path: str, thermal_path: str) -> Dict[str, float]:
        """Emotion from a visible and a thermal picture of the same moment."""
        from models.fusion import FusionModel, MODEL_PATH, describe
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No fusion model at {MODEL_PATH}. Run train_all.py first.")
        if self.private:      # face_from_file keeps a copy of the face
            images = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in (visible_path, thermal_path)]
            faces = [None if i is None else self.prep.face(i) for i in images]
        else:
            faces = [self.prep.face_from_file(Path(p)) for p in (visible_path, thermal_path)]
        for face, path in zip(faces, (visible_path, thermal_path)):
            if face is None:
                raise FileNotFoundError(path)
        model = FusionModel.load()
        probs = model.predict(np.stack([describe(self.prep, f) for f in faces]))
        for emotion in sorted(model.emotions, key=probs.get, reverse=True):
            print(f"  {emotion:<10} {probs[emotion]:.1%}")
        return probs

    def process_image(
        self, path: str, save_vis: bool = True
    ) -> List[FrameResult]:
        """Wrapper for standalone static local graphics files."""
        frame = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if frame is None:
            raise FileNotFoundError(path)
        if frame.dtype != np.uint8:
            frame = cv2.normalize(frame, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem    = Path(path).stem
        results = self.process_frame(
            frame, frame_id=0, save_vis=save_vis, prefix=stem
        )

        if self.private:
            out = self.save_readings(results, stem)
        else:
            ann = frame.copy()
            for r, box in zip(results, self.boxes):
                ann = draw_hud(ann, r, box)
            out = str(C.OUTPUT_DIR / f"{stem}_result.jpg")
            cv2.imwrite(out, ann)
        print(f"[Pipeline] Process Complete. Result saved → {out}")

        for r in results:
            print(f"\n[Face Summary] Top Emotion: {r.top_emotion} ({r.top_emotion_conf:.1%})")
            print(f"               Fatigue State: {r.fatigue_state}")
            print(f"               Cognitive: {r.cognitive_score:.3f} | Physical: {r.physical_score:.3f}")

        return results

    def process_video(
        self,
        path:      str,
        skip:      int  = 3,
        show_live: bool = False,
        save_out:  bool = True,
    ) -> List[FrameResult]:
        """Applies sequential evaluation pipelines across local tracking videos."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"Cannot open target item: {path}")

        self.follow_drowsiness, self.drowsy = True, DrowsinessTracker()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stem = Path(path).stem

        writer = None
        if save_out and not self.private:
            C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = str(C.OUTPUT_DIR / f"{stem}_annotated.mp4")
            fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
            writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        all_results = []
        latest      = []
        fid         = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if fid % skip == 0:
                latest = self.process_frame(frame, frame_id=fid)
                all_results.extend(latest)
            # Skipped frames keep the last reading, so the overlay does not flicker
            for r, box in zip(latest, self.boxes):
                frame = draw_hud(frame, r, box)

            if writer:
                writer.write(frame)
            if show_live:
                cv2.imshow("IR Monitor — Video Loop Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            fid += 1

        cap.release()
        if writer:
            writer.release()
        if show_live:
            cv2.destroyAllWindows()
        if self.private:
            print(f"[Pipeline] Readings saved → {self.save_readings(all_results, stem)}")
        print(f"[Pipeline] Video processing loop finished. {fid} frames handled.")
        return all_results

    def process_webcam(self, cam_id: int = 0):
        """Webcam tracking runtime sequence loop entry point."""
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise IOError(f"Cannot map tracking webcam interface index: {cam_id}")

        print("\n[Webcam Monitoring Active] System Running Live Processing Loops...")
        print("  Q = Quit Loop | S = Save Final Analysis | V = Visualise ROI Overlay")

        self.follow_drowsiness, self.drowsy = True, DrowsinessTracker()
        show_roi  = False
        fid       = 0
        t_prev    = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rs   = self.process_frame(frame, frame_id=fid)
            clean = frame.copy() if show_roi else None

            for r, box in zip(rs, self.boxes):
                frame = draw_hud(frame, r, box)

                if show_roi:
                    crop    = self.detector.crop_face(clean, box)
                    if crop.size > 0:
                        aligned = self.aligner.align(crop)
                        roi_vis = self.roi_ex.draw_roi_boxes(aligned, stats=self.roi_ex.thermal_stats(self.roi_ex.extract_grey(aligned)))
                        ih, iw  = roi_vis.shape[:2]
                        scale   = 180 / max(ih, iw)
                        inset   = cv2.resize(roi_vis, (int(iw*scale), int(ih*scale)))
                        fh, fw  = frame.shape[:2]
                        bx      = fw - inset.shape[1] - 5
                        by      = fh - inset.shape[0] - 40 if not (rs and rs[0].intervention_flag) else fh - inset.shape[0] - 70
                        frame[by:by+inset.shape[0], bx:bx+inset.shape[1]] = inset

            t_now    = time.time()
            fps_live = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev   = t_now
            cv2.putText(frame, f"FPS: {fps_live:.1f}", (10, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("IR Human Monitor — Webcam Interface Run", frame)
            key = cv2.waitKey(1) & 0xFF

            if   key == ord("q"):  break
            elif key == ord("s"):  self.save_report()
            elif key == ord("v"):  show_roi = not show_roi

            fid += 1

        cap.release()
        cv2.destroyAllWindows()
        self.save_report()

    @staticmethod
    def save_readings(results: List[FrameResult], name: str) -> str:
        """The readings as a table: no picture, and nothing a face could be drawn from."""
        C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = C.OUTPUT_DIR / f"{name}_readings.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            table = csv.writer(f)
            table.writerow(["frame", "emotion", "confidence", "cognitive", "physical", "alertness", "fatigue", "drowsiness"])
            for r in results:
                table.writerow([r.frame_id, r.top_emotion, round(r.top_emotion_conf, 4), round(r.cognitive_score, 4),
                                round(r.physical_score, 4), round(r.alertness_score, 4), r.fatigue_state,
                                "" if r.drowsiness is None else round(r.drowsiness, 4)])
        return str(out)

    def save_report(self):
        """Saves current analysis summary trends graph distributions."""
        C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.session.print_summary()
        out = str(C.OUTPUT_DIR / "session_report.png")
        self.session.plot_session(save_path=out, show=False)

    def process_webcam_debug(self, cam_id: int = 0):
        """
        Live multi-stage debug view + fatigue HUD, all in one window:
          [1] Detection box on raw feed
          [2] FaceMesh landmark overlay
          [3] Aligned 256x256 face
          [4] Aligned face with ROI boxes drawn on it
          [5] Live 7-class emotion bar chart
          Bottom strip: fatigue HUD (COG/PHY/ALT gauges, state, intervention flag)

        Controls: q = quit | m = toggle full 468pt mesh | s = save frame | r = save session report
        """
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise IOError(f"Cannot open webcam index: {cam_id}")

        print("\n[Debug Webcam] Live multi-stage pipeline + fatigue HUD running...")
        print("  Q = Quit | M = Toggle full mesh | S = Save frame | R = Save session report")

        draw_full_mesh = True
        fid = 0
        t_prev = time.time()
        C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fps = 1.0 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()

            raw_panel  = frame.copy()
            mesh_panel = frame.copy()
            aligned_bgr = None
            roi_panel   = None
            probs       = {}
            result      = None

            detections = self.detector.detect(frame)

            if detections:
                box = detections[0]["box"]
                x1, y1, x2, y2 = box
                cv2.rectangle(raw_panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(raw_panel, f"Face {detections[0]['conf']:.2f}",
                            (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

                crop = self.detector.crop_face(frame, box)

                if crop.size > 0:
                    # Stage: landmarks drawn back onto the full frame copy
                    landmarks = self.landmark_ex.extract(crop)
                    if landmarks is not None:
                        mesh_crop = self.landmark_ex.draw_landmarks(
                            crop, landmarks, draw_all=draw_full_mesh)
                        ch, cw = mesh_crop.shape[:2]
                        ph, pw = mesh_panel.shape[:2]
                        y_end, x_end = min(y1 + ch, ph), min(x1 + cw, pw)
                        if y1 >= 0 and x1 >= 0 and y_end > y1 and x_end > x1:
                            mesh_panel[y1:y_end, x1:x_end] = mesh_crop[:y_end - y1, :x_end - x1]

                    # Stage: alignment
                    aligned_bgr, align_info = self.aligner.align_with_info(crop)

                    if align_info.get("landmarks_found") and aligned_bgr is not None and aligned_bgr.size > 0:
                        # Stage: ROI extraction + boxes
                        roi_panel  = self.roi_ex.draw_roi_boxes(aligned_bgr, stats=None)
                        grey_rois  = self.roi_ex.extract_grey(aligned_bgr)
                        temp_stats = self.roi_ex.thermal_stats(grey_rois)
                        therm_diff = self.roi_ex.differential_analysis(temp_stats)
                        
                        feat_vec   = self.feat_ex.extract_all_rois(self.roi_ex.extract_enhanced(aligned_bgr))

                        # Stage: emotion recognition (CNN + SVM + RF ensemble)
                        probs = self._emotions(crop, aligned_bgr, feat_vec)

                        # Stage: fatigue scoring
                        result = self.scorer.score(fid, probs, temp_stats, therm_diff)
                        self.session.add(result)
                    else:
                        cv2.putText(raw_panel, "Alignment: no landmarks", (20, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            else:
                cv2.putText(raw_panel, "SCANNING: NO FACE DETECTED", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            cv2.putText(raw_panel, f"FPS: {fps:.1f}", (20, raw_panel.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            # ── Compose mosaic ──
            p_raw   = _label_panel(_fit_into(raw_panel),   "1. DETECTION")
            p_mesh  = _label_panel(_fit_into(mesh_panel),  "2. LANDMARKS (m = toggle)")
            p_align = _label_panel(_fit_into(aligned_bgr), "3. ALIGNED FACE")
            p_roi   = _label_panel(_fit_into(roi_panel),   "4. ROI EXTRACTION")

            top_row     = _hstack_padded(p_raw, p_mesh)
            bottom_left = _hstack_padded(p_align, p_roi)

            bars = _draw_emotion_bars(probs)
            if probs:
                top_e = max(probs, key=probs.get)
                cv2.putText(bars, f"TOP: {top_e.upper()}  {probs[top_e]*100:.1f}%",
                            (6, DEBUG_PANEL - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            EMO_COLORS.get(top_e, (255, 255, 255)), 2, cv2.LINE_AA)
            if result is not None:
                sc = STATE_BGR.get(result.fatigue_state, (200, 200, 200))
                cv2.putText(bars, f"FATIGUE: {result.fatigue_state}",
                            (6, DEBUG_PANEL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            sc, 1, cv2.LINE_AA)
            bars = _label_panel(bars, "5. LIVE EMOTION RECOGNITION")

            bottom_row = _hstack_padded(bottom_left, bars)

            if bottom_row.shape[1] < top_row.shape[1]:
                pad = np.zeros((DEBUG_PANEL, top_row.shape[1] - bottom_row.shape[1], 3), np.uint8)
                bottom_row = np.hstack([bottom_row, pad])
            elif bottom_row.shape[1] > top_row.shape[1]:
                pad = np.zeros((DEBUG_PANEL, bottom_row.shape[1] - top_row.shape[1], 3), np.uint8)
                top_row = np.hstack([top_row, pad])

            mosaic = np.vstack([top_row, np.zeros((DEBUG_GAP, top_row.shape[1], 3), np.uint8), bottom_row])

            # ── Fatigue HUD strip along the bottom (FIXED window-resizing/flicker) ──
            strip_h = 34
            strip = np.full((strip_h, mosaic.shape[1], 3), (15, 15, 15), np.uint8)
            if result is not None:
                sc = STATE_BGR.get(result.fatigue_state, (200, 200, 200))
                cv2.putText(strip, f"[{result.fatigue_state}]", (10, 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, sc, 2, cv2.LINE_AA)
                cv2.putText(strip,
                            f"COG {result.cognitive_score:.2f}   PHY {result.physical_score:.2f}   "
                            f"ALT {result.alertness_score:.2f}   Dominant: {result.dominant_fatigue}",
                            (140, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
                if result.intervention_flag:
                    cv2.putText(strip, "INTERVENTION REQUIRED", (mosaic.shape[1] - 260, 23),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 76, 231), 2, cv2.LINE_AA)
            else:
                cv2.putText(strip, "[NO VISIBLE PATIENT ID FACE DETECTED]", (10, 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1, cv2.LINE_AA)
            
            mosaic = np.vstack([mosaic, strip])

            cv2.imshow("IR Pipeline — Live Debug + Fatigue HUD", mosaic)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                draw_full_mesh = not draw_full_mesh
            elif key == ord('s') and self.private:
                print("Private mode: pictures are not saved.")
            elif key == ord('s'):
                out_path = str(C.OUTPUT_DIR / f"debug_frame_{int(time.time())}.jpg")
                cv2.imwrite(out_path, mosaic)
                print(f"[Saved] {out_path}")
            elif key == ord('r'):
                self.save_report()

            fid += 1

        cap.release()
        cv2.destroyAllWindows()
        self.save_report()


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human Monitoring System: emotion and fatigue from face images")
    parser.add_argument("cmd", choices=["image", "video", "webcam", "webcam-debug", "demo", "pair"])
    parser.add_argument("input_path", nargs="?", help="Local path parameter context details")
    parser.add_argument("thermal_path", nargs="?", help="Thermal picture of the same moment, for 'pair'")
    parser.add_argument("--private", action="store_true", help="Save numbers only, never a picture of a face")
    args = parser.parse_args()

    pipeline = HumanMonitorPipeline(private=args.private) if args.cmd != "demo" else None

    if args.cmd == "image":
        if not args.input_path:
            print("Provide path to image target tracker item.")
        else:
            pipeline.process_image(args.input_path)
    elif args.cmd == "pair":
        if not args.input_path or not args.thermal_path:
            print("Usage: python pipeline.py pair visible.jpg thermal.jpg")
        else:
            pipeline.process_pair(args.input_path, args.thermal_path)
    elif args.cmd == "webcam":
        pipeline.process_webcam()
    elif args.cmd == "webcam-debug":
        pipeline.process_webcam_debug()
    elif args.cmd == "video":
        if not args.input_path:
            print("Provide processing target tracker video path.")
        else:
            pipeline.process_video(args.input_path, show_live=True)
    elif args.cmd == "demo":
        from analysis.fatigue import run_demo
        run_demo()
        pass
