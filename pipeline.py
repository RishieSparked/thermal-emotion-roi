#!/usr/bin/env python3
"""
pipeline.py
===========
MAIN ENTRY POINT — Full Integrated 10-Stage IR Human Monitoring Pipeline
"""

import os
import sys
import cv2
import time
import argparse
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
from core.face_alignment    import FaceAligner
# FIXED: Pointing correctly to core.roi_extraction and importing ROIExtractor
from core.roi_extraction    import ROIExtractor, ThermalPreprocessor
from core.feature_extraction import FeatureExtractor

from models.cnn_models    import build_model, IREmotionModel, ARCH_REGISTRY
from models.classical_ml  import SVMEmotionClassifier, RFEmotionClassifier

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
    ):
        self.classifier = classifier

        print("\n" + "─" * 55)
        print("  IR Human Monitoring Pipeline  — Initialising Execution Order")
        print("─" * 55)

        # Stage 1: Detection
        self.detector = IRFaceDetector(yolo_weights)

        # Stage 2: Alignment
        self.aligner  = FaceAligner()

        # Stage 3: ROI Extraction (FIXED to use correct class)
        self.roi_ex = ROIExtractor()

        # Stage 4: Feature Extraction
        self.feat_ex  = FeatureExtractor()

        # Stage 5: Loading ML Classifiers
        print(f"[Pipeline] Loading CNN Architecture: {cnn_arch}")
        # An untrained network would only add noise, so it is used once trained weights exist
        self.cnn = None
        resolved_cnn = Path(cnn_weights or C.MODEL_DIR / f"{cnn_arch}.pt")
        if resolved_cnn.exists():
            self.cnn = build_model(cnn_arch, pretrained=False).load_weights(str(resolved_cnn))
        else:
            print(f"[Pipeline] No trained CNN at {resolved_cnn}")

        # FIXED: Try to locate trained SVM model automatically from defaults
        self.svm = SVMEmotionClassifier()
        resolved_svm = svm_path or (C.MODEL_DIR / "svm.pkl")
        if resolved_svm and Path(resolved_svm).exists():
            self.svm.load(str(resolved_svm))

        # FIXED: Try to locate trained RF model automatically from defaults
        self.rf = RFEmotionClassifier()
        resolved_rf = rf_path or (C.MODEL_DIR / "rf.pkl")
        if resolved_rf and Path(resolved_rf).exists():
            self.rf.load(str(resolved_rf))

        if self.cnn is None and not self.svm.is_fitted and not self.rf.is_fitted:
            print("[Pipeline] WARNING: no trained models found. Every emotion will score the same.")

        # Fatigue Scoring & Analytics tracking
        self.scorer  = FatigueScorer()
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
        # 1. Detection
        detections = self.detector.detect(frame)
        if not detections:
            return []

        results = []
        for fi, det in enumerate(detections):
            # Crop
            crop = self.detector.crop_face(frame, det["box"])
            if crop.size == 0:
                continue

            # 2. Alignment
            aligned = self.aligner.align(crop)

            # 3. ROI Extraction & Statistical Capture
            grey_rois  = self.roi_ex.extract_grey(aligned)
            temp_stats = self.roi_ex.thermal_stats(grey_rois)
            therm_diff = self.roi_ex.differential_analysis(temp_stats)

            # 4. Texture Feature Processing (LBP + HOG)
            feat_vec = self.feat_ex.extract_all_rois(self.roi_ex.extract_enhanced(aligned))

            # 5. ML Engine Ensemble Fusion
            probs = self._classify(aligned, feat_vec)

            # 6. Fatigue Scoring Calculations
            result = self.scorer.score(frame_id, probs, temp_stats, therm_diff)
            self.session.add(result)
            results.append(result)

            # Optional visual diagnostic exports
            if save_vis:
                tag = f"{prefix}_f{frame_id:05d}_face{fi}"
                roi_vis = self.roi_ex.draw_roi_boxes(aligned, stats=temp_stats)
                cv2.imwrite(str(C.OUTPUT_DIR / f"{tag}_roi.jpg"), roi_vis)
                self.roi_ex.plot_thermal_grid(
                    grey_rois, stats=temp_stats, diff=therm_diff,
                    save_path=str(C.OUTPUT_DIR / f"{tag}_thermal.png"),
                )

        return results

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

        stem    = Path(path).stem
        results = self.process_frame(
            frame, frame_id=0, save_vis=save_vis, prefix=stem
        )

        dets = self.detector.detect(frame)
        ann  = frame.copy()
        for r, d in zip(results, dets):
            ann = draw_hud(ann, r, d["box"])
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

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stem = Path(path).stem

        writer = None
        if save_out:
            out_path = str(C.OUTPUT_DIR / f"{stem}_annotated.mp4")
            fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
            writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        all_results = []
        fid         = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if fid % skip == 0:
                rs   = self.process_frame(frame, frame_id=fid)
                dets = self.detector.detect(frame)
                for r, d in zip(rs, dets):
                    frame = draw_hud(frame, r, d["box"])
                all_results.extend(rs)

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
        print(f"[Pipeline] Video processing loop finished. {fid} frames handled.")
        return all_results

    def process_webcam(self, cam_id: int = 0):
        """Webcam tracking runtime sequence loop entry point."""
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise IOError(f"Cannot map tracking webcam interface index: {cam_id}")

        print("\n[Webcam Monitoring Active] System Running Live Processing Loops...")
        print("  Q = Quit Loop | S = Save Final Analysis | V = Visualise ROI Overlay")

        show_roi  = False
        fid       = 0
        t_prev    = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rs   = self.process_frame(frame, frame_id=fid)
            dets = self.detector.detect(frame)

            for r, d in zip(rs, dets):
                frame = draw_hud(frame, r, d["box"])

                if show_roi:
                    crop    = self.detector.crop_face(frame, d["box"])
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

    def save_report(self):
        """Saves current analysis summary trends graph distributions."""
        self.session.print_summary()
        out = str(C.OUTPUT_DIR / "session_report.png")
        self.session.plot_session(save_path=out, show=False)


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IR Monitoring Execution CLI Launcher Mode Option Tracks")
    parser.add_argument("cmd", choices=["image", "video", "webcam", "demo"])
    parser.add_argument("input_path", nargs="?", help="Local path parameter context details")
    args = parser.parse_args()

    pipeline = HumanMonitorPipeline() if args.cmd != "demo" else None

    if args.cmd == "image":
        if not args.input_path:
            print("Provide path to image target tracker item.")
        else:
            pipeline.process_image(args.input_path)
    elif args.cmd == "webcam":
        pipeline.process_webcam()
    elif args.cmd == "video":
        if not args.input_path:
            print("Provide processing target tracker video path.")
        else:
            pipeline.process_video(args.input_path, show_live=True)
    elif args.cmd == "demo":
        from analysis.fatigue import run_demo
        run_demo()
        pass