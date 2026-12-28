"""
core/face_detection.py
======================
STAGE 1 — Face Detection using YOLOv8

What this file does:
  • Loads a YOLOv8 model (pre-trained or IR fine-tuned)
  • Detects all faces in an image or video frame
  • Returns bounding boxes, confidence scores
  • Crops each detected face with padding
  • Supports IR fine-tuning on Terravic / Charlotte datasets
  • Can run standalone — see __main__ block at the bottom

Run standalone:
  python core/face_detection.py --image path/to/photo.jpg
  python core/face_detection.py --video path/to/video.mp4
  python core/face_detection.py --webcam
  python core/face_detection.py --finetune data/ir_faces.yaml
"""

import os
import sys
import cv2
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make sure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics:  pip install ultralytics")

import config as C


# ─────────────────────────────────────────────────────────────────────────────
#  Helper — ensure BGR for YOLO
# ─────────────────────────────────────────────────────────────────────────────

def to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert any image format to 3-channel BGR for YOLO."""
    if frame is None:
        raise ValueError("Received None frame")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame  # already BGR


# ─────────────────────────────────────────────────────────────────────────────
#  IRFaceDetector
# ─────────────────────────────────────────────────────────────────────────────

class IRFaceDetector:
    """
    YOLOv8 face detector optimised for infrared / thermal images.

    Why YOLOv8 for IR?
    ──────────────────
    • Best speed/accuracy trade-off for real-time thermal monitoring
    • IR fine-tuning on Terravic + Charlotte datasets outperforms
      all other detectors tested (Haar, DNN, RetinaFace)
    • Works on both 8-bit processed and 16-bit raw thermal (after normalisation)

    Usage:
        detector = IRFaceDetector("yolov8n.pt")
        detections = detector.detect(frame)
        for det in detections:
            crop = detector.crop_face(frame, det["box"])
    """

    def __init__(self, weights: str = C.YOLO_WEIGHTS):
        """
        Args:
            weights: path to .pt weights file.
                     "yolov8n.pt" is auto-downloaded from Ultralytics on first run.
                     Replace with your IR fine-tuned weights for best accuracy.
        """
        print(f"[IRFaceDetector] Loading weights: {weights}")
        self.model   = YOLO(weights)
        self.weights = weights
        print(f"[IRFaceDetector] Model ready.")

    # ─────────────────────────────────────────────────────────────────────────
    #  Core detection
    # ─────────────────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect all faces in a single frame.

        Args:
            frame: numpy array — greyscale (H,W), BGR (H,W,3),
                   pseudo-colour thermal (H,W,3), or 16-bit raw (auto-normalised)

        Returns:
            List of detection dicts, sorted by face area (largest first):
            [
              {
                "box":  (x1, y1, x2, y2),   # pixel coordinates
                "conf": 0.92,               # confidence 0–1
                "cls":  0,                  # class index (0 = face)
                "area": 18432,              # pixel area (w × h)
              },
              ...
            ]
        """
        # Normalise 16-bit raw thermal to 8-bit
        if frame.dtype == np.uint16:
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        inp     = to_bgr(frame)
        results = self.model.predict(
            inp,
            imgsz      = C.YOLO_IMGSZ,
            conf       = C.YOLO_CONF,
            iou        = C.YOLO_IOU,
            verbose    = False,
            agnostic_nms = True,   # class-agnostic NMS (good for single-class)
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            detections.append({
                "box":  (x1, y1, x2, y2),
                "conf": float(box.conf[0]),
                "cls":  int(box.cls[0]),
                "area": (x2 - x1) * (y2 - y1),
            })

        # Largest face first (primary subject)
        detections.sort(key=lambda d: -d["area"])
        return detections

    def detect_largest(self, frame: np.ndarray) -> Optional[Dict]:
        """Convenience — returns only the largest detected face, or None."""
        dets = self.detect(frame)
        return dets[0] if dets else None

    # ─────────────────────────────────────────────────────────────────────────
    #  Face cropping
    # ─────────────────────────────────────────────────────────────────────────

    def crop_face(
        self,
        frame: np.ndarray,
        box:   Tuple[int, int, int, int],
        pad:   float = 0.18,
    ) -> np.ndarray:
        """
        Crop the detected face region with padding.

        Args:
            frame: original full frame
            box:   (x1, y1, x2, y2) pixel coordinates from detect()
            pad:   fractional padding on each side (default 18%)
                   Larger pad captures more forehead/chin thermal region

        Returns:
            Cropped face patch (numpy array, same dtype as input)
        """
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]

        # Add padding
        pw = int((x2 - x1) * pad)
        ph = int((y2 - y1) * pad)

        # Clamp to image boundaries
        x1c = max(0, x1 - pw)
        y1c = max(0, y1 - ph)
        x2c = min(w, x2 + pw)
        y2c = min(h, y2 + ph)

        crop = frame[y1c:y2c, x1c:x2c].copy()
        return crop

    def crop_all_faces(
        self,
        frame: np.ndarray,
        pad:   float = 0.18,
    ) -> List[Tuple[np.ndarray, Dict]]:
        """
        Detect and crop all faces in one call.

        Returns:
            List of (face_crop, detection_dict) tuples
        """
        dets = self.detect(frame)
        return [(self.crop_face(frame, d["box"], pad), d) for d in dets]

    # ─────────────────────────────────────────────────────────────────────────
    #  Visualisation
    # ─────────────────────────────────────────────────────────────────────────

    def draw_detections(
        self,
        frame:     np.ndarray,
        detections: List[Dict],
        color:     Tuple[int, int, int] = (0, 220, 255),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes and confidence labels on a copy of the frame.

        Args:
            frame:      original frame (not modified)
            detections: list from detect()
            color:      BGR colour for boxes
            thickness:  box line thickness

        Returns:
            Annotated frame copy
        """
        vis = frame.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["box"]
            conf = det["conf"]

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

            # Confidence badge
            label = f"face {i}  {conf:.2f}"
            (lw, lh), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - lh - bl - 4), (x1 + lw + 4, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, y1 - bl - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Frame counter
        cv2.putText(vis, f"Faces detected: {len(detections)}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return vis

    def save_crops(
        self,
        frame:     np.ndarray,
        detections: List[Dict],
        out_dir:   str = str(C.OUTPUT_DIR),
        prefix:    str = "face",
    ) -> List[str]:
        """Save each face crop to disk. Returns list of saved paths."""
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for i, det in enumerate(detections):
            crop = self.crop_face(frame, det["box"])
            p    = os.path.join(out_dir, f"{prefix}_{i:03d}.jpg")
            cv2.imwrite(p, crop)
            paths.append(p)
        return paths

    # ─────────────────────────────────────────────────────────────────────────
    #  Fine-tuning on IR datasets
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def finetune(
        data_yaml:    str,
        base_weights: str = "yolov8n.pt",
        epochs:       int = C.YOLO_FINETUNE_EPOCHS,
        imgsz:        int = C.YOLO_IMGSZ,
        project:      str = "runs/ir_detect",
        name:         str = "ir_finetuned",
        device:       str = "",           # "" = auto (GPU if available)
    ) -> str:
        """
        Fine-tune YOLOv8 on an IR thermal face dataset.

        Dataset structure expected:
            data/ir_faces/
              images/
                train/   *.jpg  *.png  *.tiff
                val/     *.jpg  ...
              labels/
                train/   *.txt   (YOLO format: class cx cy w h)
                val/     *.txt

        data.yaml example:
            path: ./data/ir_faces
            train: images/train
            val:   images/val
            nc: 1
            names: ['face']

        IR-specific augmentation:
            hsv_h=0.0  — no colour hue in thermal images
            hsv_s=0.0  — no saturation in thermal images
            hsv_v=0.4  — temperature/brightness variation OK

        Returns:
            Path to best.pt weights file
        """
        model = YOLO(base_weights)
        model.train(
            data        = data_yaml,
            epochs      = epochs,
            imgsz       = imgsz,
            project     = project,
            name        = name,
            device      = device,
            # Augmentation
            augment     = True,
            hsv_h       = 0.0,    # no hue (IR has no colour)
            hsv_s       = 0.0,    # no saturation
            hsv_v       = 0.4,    # thermal brightness variation
            flipud      = 0.0,    # no vertical flip (upside-down faces)
            fliplr      = 0.5,    # horizontal flip OK
            mosaic      = 1.0,    # mosaic augmentation
            degrees     = 10,     # rotation
            translate   = 0.1,
            scale       = 0.4,
            # Optimiser
            optimizer   = "AdamW",
            lr0         = 1e-3,
            weight_decay = 5e-4,
            warmup_epochs = 3,
            patience    = 15,
            save_period = 10,
            plots       = True,
        )
        best = f"{project}/{name}/weights/best.pt"
        print(f"[finetune] Best weights saved to: {best}")
        return best

    @staticmethod
    def validate(weights: str, data_yaml: str):
        """
        Run validation benchmark on IR dataset.
        Prints mAP50 and mAP50-95.
        """
        model   = YOLO(weights)
        metrics = model.val(data=data_yaml, imgsz=C.YOLO_IMGSZ)
        print(f"mAP50    : {metrics.box.map50:.4f}")
        print(f"mAP50-95 : {metrics.box.map:.4f}")
        return metrics


# ─────────────────────────────────────────────────────────────────────────────
#  Processing helpers (image / video / webcam)
# ─────────────────────────────────────────────────────────────────────────────

def process_image(
    image_path: str,
    weights:    str = C.YOLO_WEIGHTS,
    save:       bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Run face detection on a single image file.

    Returns: (annotated_frame, detections)
    """
    frame = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    if frame.dtype == np.uint16:
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    detector   = IRFaceDetector(weights)
    detections = detector.detect(frame)
    annotated  = detector.draw_detections(frame, detections)

    print(f"[Image] {Path(image_path).name} — {len(detections)} face(s) detected")
    for i, d in enumerate(detections):
        print(f"  Face {i}: box={d['box']}  conf={d['conf']:.3f}  area={d['area']}px²")

    if save:
        out = str(C.OUTPUT_DIR / f"{Path(image_path).stem}_detected.jpg")
        cv2.imwrite(out, annotated)
        print(f"[Image] Saved → {out}")

        # Save individual crops
        paths = detector.save_crops(frame, detections,
                                    prefix=Path(image_path).stem)
        for p in paths:
            print(f"[Image] Crop saved → {p}")

    return annotated, detections


def process_video(
    video_path: str,
    weights:    str = C.YOLO_WEIGHTS,
    skip:       int = 1,
    show:       bool = True,
    save:       bool = False,
):
    """
    Run face detection on every N-th frame of a video.

    Args:
        video_path: path to .mp4 / .avi / etc.
        weights:    YOLO weights path
        skip:       process every N-th frame (1 = all frames)
        show:       display live preview
        save:       write annotated video to outputs/
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save:
        out_path = str(C.OUTPUT_DIR / f"{Path(video_path).stem}_detected.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    detector = IRFaceDetector(weights)
    fid      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if fid % skip == 0:
            dets      = detector.detect(frame)
            annotated = detector.draw_detections(frame, dets)
        else:
            annotated = frame

        if writer:
            writer.write(annotated)
        if show:
            cv2.imshow("IR Face Detection — Video", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        fid += 1

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[Video] Processed {fid} frames.")


def process_webcam(
    cam_id:  int = 0,
    weights: str = C.YOLO_WEIGHTS,
):
    """
    Live face detection from webcam or IR camera.
    Press Q to quit, S to save current frame.
    """
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera {cam_id}")

    detector = IRFaceDetector(weights)
    print("[Webcam] Running. Press Q to quit, S to save frame.")

    import time
    fid    = 0
    t_prev = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets      = detector.detect(frame)
        annotated = detector.draw_detections(frame, dets)

        # FPS overlay
        t_now    = time.time()
        fps_real = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev   = t_now
        cv2.putText(annotated, f"FPS: {fps_real:.1f}",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 255, 200), 1, cv2.LINE_AA)

        cv2.imshow("IR Face Detection — Webcam", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            out = str(C.OUTPUT_DIR / f"webcam_frame_{fid:05d}.jpg")
            cv2.imwrite(out, annotated)
            print(f"[Webcam] Saved → {out}")

        fid += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[Webcam] Done. {fid} frames processed.")


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 1 — YOLOv8 IR Face Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python core/face_detection.py --image photo.jpg
  python core/face_detection.py --image photo.jpg --weights my_ir_yolo.pt
  python core/face_detection.py --video session.mp4 --skip 3 --show
  python core/face_detection.py --webcam --cam_id 0
  python core/face_detection.py --finetune data/ir_faces.yaml --epochs 60
        """,
    )
    parser.add_argument("--image",     help="Path to image file")
    parser.add_argument("--video",     help="Path to video file")
    parser.add_argument("--webcam",    action="store_true", help="Use webcam")
    parser.add_argument("--finetune",  help="Path to data.yaml for YOLO fine-tuning")
    parser.add_argument("--validate",  help="Weights path for validation")
    parser.add_argument("--data_yaml", help="data.yaml for validation", default="data/ir_faces.yaml")
    parser.add_argument("--weights",   default=C.YOLO_WEIGHTS, help="YOLO weights")
    parser.add_argument("--cam_id",    type=int, default=0, help="Webcam device ID")
    parser.add_argument("--skip",      type=int, default=1, help="Process every N frames")
    parser.add_argument("--show",      action="store_true", help="Show live preview")
    parser.add_argument("--epochs",    type=int, default=C.YOLO_FINETUNE_EPOCHS)
    args = parser.parse_args()

    if args.image:
        process_image(args.image, weights=args.weights)
    elif args.video:
        process_video(args.video, weights=args.weights,
                      skip=args.skip, show=args.show, save=True)
    elif args.webcam:
        process_webcam(cam_id=args.cam_id, weights=args.weights)
    elif args.finetune:
        IRFaceDetector.finetune(args.finetune, epochs=args.epochs)
    elif args.validate:
        IRFaceDetector.validate(args.validate, args.data_yaml)
    else:
        parser.print_help()
