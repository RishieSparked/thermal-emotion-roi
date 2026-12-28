# pipeline_fused_webcam.py
import argparse
import cv2
import time
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.face_detection import IRFaceDetector
from core.face_alignment import FaceAligner
from core.roi_extraction import ROIExtractor
from core.feature_extraction import FeatureExtractor
import config as C

def run_webcam_pipeline(camera_index: int = 0):
    print("\n" + "="*50 + "\n RUNNING LIVE WEBCAM PIPELINE \n" + "="*50)
    detector = IRFaceDetector(C.YOLO_WEIGHTS)
    aligner = FaceAligner()
    roi_extractor = ROIExtractor()
    feature_extractor = FeatureExtractor()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Error] Could not open camera {camera_index}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break

        fps = 1.0 / max((time.time() - prev_time), 1e-6)
        prev_time = time.time()
        display_frame = frame.copy()

        detections = detector.detect(frame)
        if detections:
            box = detections[0]["box"]
            cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(display_frame, f"Face: {detections[0]['conf']:.2f}", (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            face_crop = detector.crop_face(frame, box)
            aligned_face, align_info = aligner.align_with_info(face_crop)

            if align_info.get("landmarks_found"):
                grey_rois = roi_extractor.extract_grey(aligned_face)
                enhanced_rois = roi_extractor.extract_enhanced(aligned_face)
                stats = roi_extractor.thermal_stats(grey_rois)
                diff = roi_extractor.differential_analysis(stats)
                _ = feature_extractor.extract_all_rois(enhanced_rois) # Feature Extraction run

                # Right overlay corner panel
                mini_aligned = cv2.resize(aligned_face, (140, 140))
                mini_overlay = roi_extractor.draw_roi_boxes(mini_aligned, stats=None)
                h, w, _ = display_frame.shape
                display_frame[10:150, w-150:w-10] = mini_overlay

                # Metrics render
                y_offset = 40
                cv2.putText(display_frame, "PHYSIOLOGICAL METRICS", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                for metric_name, val in diff.items():
                    y_offset += 20
                    cv2.putText(display_frame, f"{metric_name}: {val:+.2f}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        else:
            cv2.putText(display_frame, "SCANNING: NO FACE DETECTED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(display_frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("Fused Thermal Facial Pipeline", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="Webcam identifier index")
    args = parser.parse_args()
    run_webcam_pipeline(camera_index=args.device)