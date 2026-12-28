"""
core/face_alignment.py
======================
STAGE 2 — Face Alignment using MediaPipe FaceMesh

What this file does:
  • Detects 468 facial landmarks using MediaPipe FaceMesh
  • Corrects head roll (makes eye-line horizontal)
  • Normalises scale (fixes inter-ocular distance)
  • Outputs a canonical 256×256 aligned face
  • Without alignment: ROI patches drift with head pose → wrong thermal reads
  • With alignment: all 5 ROIs land on consistent anatomy every frame

Run standalone:
  python core/face_alignment.py --image photo.jpg
  python core/face_alignment.py --webcam
  python core/face_alignment.py --video session.mp4
"""

import os
import sys
import cv2
import argparse
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import mediapipe as mp
except ImportError:
    raise ImportError("Install mediapipe:  pip install mediapipe")

import config as C


# ─────────────────────────────────────────────────────────────────────────────
#  MediaPipe landmark index groups
# ─────────────────────────────────────────────────────────────────────────────

# Eye landmark indices (inner + outer + upper + lower)
LEFT_EYE_INDICES  = [33,  160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Nose, mouth corners
NOSE_TIP_IDX   = 1
MOUTH_LEFT_IDX = 61
MOUTH_RIGHT_IDX= 291

# Forehead and chin (for face boundary estimation)
FOREHEAD_IDX   = 10
CHIN_IDX       = 152


# ─────────────────────────────────────────────────────────────────────────────
#  Landmark extractor
# ─────────────────────────────────────────────────────────────────────────────

class FaceLandmarkExtractor:
    """
    Wraps MediaPipe FaceMesh for reliable landmark detection on IR images.

    MediaPipe works on greyscale-converted IR because it was trained on
    RGB but uses intensity patterns that transfer to thermal imagery.

    Returns 468 (x, y) pixel coordinates for each detected face.
    """

    def __init__(
        self,
        max_faces:         int   = 1,
        min_det_conf:      float = 0.25,
        min_track_conf:    float = 0.25,
        static_image_mode: bool  = True,    # True for single images
    ):
        mesh_mod = mp.solutions.face_mesh
        self.face_mesh = mesh_mod.FaceMesh(
            static_image_mode        = static_image_mode,
            max_num_faces            = max_faces,
            refine_landmarks         = True,     # enables iris landmarks
            min_detection_confidence = min_det_conf,
            min_tracking_confidence  = min_track_conf,
        )
        print("[FaceLandmarkExtractor] MediaPipe FaceMesh initialised.")

    def extract(
        self,
        image: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Extract 468 face landmarks from a single image.

        Args:
            image: any format (grey, BGR, 16-bit) — auto converted to RGB

        Returns:
            (468, 2) float32 array of (x_pixel, y_pixel) coordinates,
            or None if no face detected.
        """
        rgb, h, w = self._to_rgb(image)
        result    = self.face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            return None

        lm  = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return pts   # shape: (468, 2)

    def extract_all(
        self,
        image: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Extract landmarks for ALL faces in the image.

        Returns:
            List of (468, 2) arrays — one per detected face.
        """
        rgb, h, w = self._to_rgb(image)
        result    = self.face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            return []

        faces = []
        for face_lm in result.multi_face_landmarks:
            pts = np.array([[p.x * w, p.y * h] for p in face_lm.landmark],
                           dtype=np.float32)
            faces.append(pts)
        return faces

    def get_keypoints(
        self,
        landmarks: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Extract key anatomical points from full 468-landmark array.

        Returns dict with:
            left_eye   — mean of 6 left-eye corner points
            right_eye  — mean of 6 right-eye corner points
            eye_centre — midpoint between eyes
            nose_tip   — nose tip point
            mouth_left — left mouth corner
            mouth_right— right mouth corner
            forehead   — estimated forehead centre
            chin       — chin centre
        """
        left_eye  = landmarks[LEFT_EYE_INDICES].mean(axis=0)
        right_eye = landmarks[RIGHT_EYE_INDICES].mean(axis=0)
        return {
            "left_eye":    left_eye,
            "right_eye":   right_eye,
            "eye_centre":  (left_eye + right_eye) / 2.0,
            "nose_tip":    landmarks[NOSE_TIP_IDX],
            "mouth_left":  landmarks[MOUTH_LEFT_IDX],
            "mouth_right": landmarks[MOUTH_RIGHT_IDX],
            "forehead":    landmarks[FOREHEAD_IDX],
            "chin":        landmarks[CHIN_IDX],
        }

    def draw_landmarks(
        self,
        image:      np.ndarray,
        landmarks:  np.ndarray,
        draw_all:   bool = False,
        color:      Tuple[int, int, int] = (0, 220, 255),
        keypoints_color: Tuple[int, int, int] = (255, 80, 80),
    ) -> np.ndarray:
        """
        Draw landmarks on a copy of the image.

        Args:
            draw_all: if True, draw all 468 points; if False, draw key points only
        """
        vis = image.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        if draw_all:
            for pt in landmarks.astype(int):
                cv2.circle(vis, tuple(pt), 1, color, -1, cv2.LINE_AA)

        # Always draw key anatomical points
        kp = self.get_keypoints(landmarks)
        for name, pt in kp.items():
            cv2.circle(vis, tuple(pt.astype(int)), 4, keypoints_color, -1, cv2.LINE_AA)
            cv2.putText(vis, name[:3], tuple(pt.astype(int) + np.array([4, -4])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, keypoints_color, 1)

        # Draw eye line
        le = kp["left_eye"].astype(int)
        re = kp["right_eye"].astype(int)
        cv2.line(vis, tuple(le), tuple(re), (0, 255, 0), 1, cv2.LINE_AA)

        return vis

    @staticmethod
    def _to_rgb(image: np.ndarray) -> Tuple[np.ndarray, int, int]:
        """Convert any image to RGB uint8 + return (rgb, h, w)."""
        if image.dtype == np.uint16:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.ndim == 3 and image.shape[2] == 4:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb = image

        h, w = rgb.shape[:2]
        return rgb, h, w


# ─────────────────────────────────────────────────────────────────────────────
#  Face Aligner
# ─────────────────────────────────────────────────────────────────────────────

class FaceAligner:
    """
    Geometrically normalises a face crop to a canonical 256×256 image.

    Alignment steps:
    ─────────────────
    1. Detect eye landmarks using MediaPipe FaceMesh
    2. Compute roll angle: angle of eye-line relative to horizontal
    3. Compute scale: ratio of desired inter-ocular distance to actual
    4. Apply affine warp: rotate + scale so eyes land at fixed positions
    5. Translate: centre the aligned face in the output canvas

    Why this matters for IR:
    ─────────────────────────
    All 5 ROI regions are defined as fixed fractions of the aligned face.
    Without alignment, a tilted head shifts the forehead ROI onto the
    nose and the nasal ROI onto the chin — completely wrong physiology.
    With alignment: forehead always covers the glabella and frontal region
    where sympathetic activation causes temperature elevation.
    """

    # Target eye positions (fraction of aligned image size)
    LEFT_EYE_X  = 0.35
    RIGHT_EYE_X = 0.65
    EYE_Y       = 0.40

    def __init__(self, target_size: int = C.ALIGNED_SIZE):
        self.target   = target_size
        self.extractor = FaceLandmarkExtractor()

    def align(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Align a face crop to canonical target_size × target_size.

        Args:
            face_crop: face crop from IRFaceDetector.crop_face()
                       Any channel count (grey, BGR, 16-bit)

        Returns:
            Aligned face (target × target), same channel count as input.
            Falls back to a simple resize if MediaPipe finds no landmarks.
        """
        landmarks = self.extractor.extract(face_crop)

        if landmarks is None:
            # Graceful fallback — resize without alignment
            return cv2.resize(face_crop, (self.target, self.target),
                              interpolation=cv2.INTER_LINEAR)

        kp  = self.extractor.get_keypoints(landmarks)
        le  = kp["left_eye"]
        re  = kp["right_eye"]

        # ── Step 1: Compute rotation angle ──────────────────────────────────
        dy    = float(re[1] - le[1])
        dx    = float(re[0] - le[0])
        angle = np.degrees(np.arctan2(dy, dx))   # degrees to rotate

        # ── Step 2: Compute scale ────────────────────────────────────────────
        dist_current = float(np.linalg.norm(re - le)) + 1e-6
        dist_desired = (self.RIGHT_EYE_X - self.LEFT_EYE_X) * self.target
        scale        = dist_desired / dist_current

        # ── Step 3: Build rotation matrix around eye midpoint ────────────────
        eye_centre = (le + re) / 2.0
        M = cv2.getRotationMatrix2D(
            center=(float(eye_centre[0]), float(eye_centre[1])),
            angle=angle,
            scale=scale,
        )

        # ── Step 4: Add translation to centre face in output canvas ──────────
        #  After rotation+scale, map eye_centre to its desired position
        M[0, 2] += self.target * 0.50 - eye_centre[0]
        M[1, 2] += self.target * self.EYE_Y - eye_centre[1]

        # ── Step 5: Apply warp ───────────────────────────────────────────────
        aligned = cv2.warpAffine(
            face_crop, M,
            (self.target, self.target),
            flags      = cv2.INTER_LINEAR,
            borderMode = cv2.BORDER_REFLECT,   # mirror-pad to avoid black borders
        )
        return aligned

    def align_with_info(
        self,
        face_crop: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Align face and also return alignment metadata.

        Returns:
            (aligned_face, info_dict)
            info_dict keys: angle, scale, left_eye, right_eye,
                            eye_centre, landmarks_found
        """
        landmarks = self.extractor.extract(face_crop)
        info      = {"landmarks_found": False, "angle": 0.0, "scale": 1.0}

        if landmarks is None:
            aligned = cv2.resize(face_crop, (self.target, self.target))
            return aligned, info

        kp    = self.extractor.get_keypoints(landmarks)
        le    = kp["left_eye"]
        re    = kp["right_eye"]
        dy    = float(re[1] - le[1])
        dx    = float(re[0] - le[0])
        angle = np.degrees(np.arctan2(dy, dx))

        dist_current = float(np.linalg.norm(re - le)) + 1e-6
        dist_desired = (self.RIGHT_EYE_X - self.LEFT_EYE_X) * self.target
        scale        = dist_desired / dist_current

        eye_centre = (le + re) / 2.0
        M = cv2.getRotationMatrix2D(
            (float(eye_centre[0]), float(eye_centre[1])), angle, scale)
        M[0, 2] += self.target * 0.50 - eye_centre[0]
        M[1, 2] += self.target * self.EYE_Y - eye_centre[1]

        aligned = cv2.warpAffine(face_crop, M, (self.target, self.target),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)

        info.update({
            "landmarks_found": True,
            "angle":      angle,
            "scale":      scale,
            "left_eye":   le.tolist(),
            "right_eye":  re.tolist(),
            "eye_centre": eye_centre.tolist(),
        })
        return aligned, info

    def align_batch(
        self,
        face_crops: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Align a list of face crops. Returns list of aligned faces."""
        return [self.align(crop) for crop in face_crops]

    def visualise_alignment(
        self,
        original:  np.ndarray,
        aligned:   np.ndarray,
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Side-by-side comparison: original crop vs aligned face.
        Draws target eye positions on the aligned face.
        """
        import cv2

        # Resize original to match aligned height
        orig_resized = cv2.resize(original, (self.target, self.target))
        if orig_resized.ndim == 2:
            orig_resized = cv2.cvtColor(orig_resized, cv2.COLOR_GRAY2BGR)

        aln = aligned.copy()
        if aln.ndim == 2:
            aln = cv2.cvtColor(aln, cv2.COLOR_GRAY2BGR)

        # Draw target eye positions on aligned face
        le_target = (int(self.LEFT_EYE_X  * self.target),
                     int(self.EYE_Y       * self.target))
        re_target = (int(self.RIGHT_EYE_X * self.target),
                     int(self.EYE_Y       * self.target))
        cv2.circle(aln, le_target, 5, (0, 255, 0),  -1)
        cv2.circle(aln, re_target, 5, (0, 255, 0),  -1)
        cv2.line(aln,   le_target, re_target, (0, 255, 0), 1)

        # Labels
        cv2.putText(orig_resized, "Original", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(aln, "Aligned", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        side_by_side = np.hstack([orig_resized, aln])

        if save_path:
            cv2.imwrite(save_path, side_by_side)
        return side_by_side


# ─────────────────────────────────────────────────────────────────────────────
#  Full detection + alignment pipeline helper
# ─────────────────────────────────────────────────────────────────────────────

def detect_and_align(
    frame:       np.ndarray,
    yolo_weights: str = C.YOLO_WEIGHTS,
    target_size:  int = C.ALIGNED_SIZE,
) -> List[Tuple[np.ndarray, np.ndarray, Dict]]:
    """
    One-call convenience: detect faces → crop → align.

    Returns:
        List of (aligned_face, original_crop, detection_info) tuples
    """
    from core.face_detection import IRFaceDetector

    detector = IRFaceDetector(yolo_weights)
    aligner  = FaceAligner(target_size)

    detections = detector.detect(frame)
    results    = []

    for det in detections:
        crop           = detector.crop_face(frame, det["box"])
        aligned, info  = aligner.align_with_info(crop)
        info.update(det)
        results.append((aligned, crop, info))

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone run
# ─────────────────────────────────────────────────────────────────────────────

def _demo_image(image_path: str, weights: str):
    """Demo: detect + align all faces in an image, save results."""
    frame = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise FileNotFoundError(image_path)
    if frame.dtype == np.uint16:
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    results = detect_and_align(frame, yolo_weights=weights)
    print(f"[Alignment] {len(results)} face(s) detected and aligned.")

    aligner = FaceAligner()

    for i, (aligned, crop, info) in enumerate(results):
        print(f"  Face {i}: angle={info.get('angle', 0):.2f}°  "
              f"scale={info.get('scale', 1):.3f}  "
              f"landmarks={'YES' if info.get('landmarks_found') else 'NO (fallback resize)'}")

        # Save aligned face
        out_aligned = str(C.OUTPUT_DIR / f"{Path(image_path).stem}_face{i}_aligned.jpg")
        cv2.imwrite(out_aligned, aligned)
        print(f"  Saved aligned → {out_aligned}")

        # Save side-by-side comparison
        vis = aligner.visualise_alignment(crop, aligned)
        out_vis = str(C.OUTPUT_DIR / f"{Path(image_path).stem}_face{i}_comparison.jpg")
        cv2.imwrite(out_vis, vis)
        print(f"  Saved comparison → {out_vis}")

        # Draw landmarks on crop
        extractor = FaceLandmarkExtractor()
        lm = extractor.extract(crop)
        if lm is not None:
            lm_img = extractor.draw_landmarks(crop, lm, draw_all=True)
            out_lm = str(C.OUTPUT_DIR / f"{Path(image_path).stem}_face{i}_landmarks.jpg")
            cv2.imwrite(out_lm, lm_img)
            print(f"  Saved landmarks → {out_lm}")


def _demo_webcam(weights: str):
    """Live webcam: detect + align + show side-by-side."""
    from core.face_detection import IRFaceDetector

    detector  = IRFaceDetector(weights)
    aligner   = FaceAligner()
    extractor = FaceLandmarkExtractor(static_image_mode=False)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam")

    print("[Webcam] Running. Q = quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets = detector.detect(frame)
        show = frame.copy()

        if dets:
            det   = dets[0]
            crop  = detector.crop_face(frame, det["box"])
            aligned = aligner.align(crop)

            # Draw detection on main frame
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(show, (x1, y1), (x2, y2), (0, 220, 255), 2)

            # Show aligned face inset (top-left)
            inset = cv2.resize(aligned if aligned.ndim == 3
                               else cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR),
                               (128, 128))
            show[5:133, 5:133] = inset
            cv2.putText(show, "Aligned", (5, 148),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

        cv2.imshow("Face Detection + Alignment", show)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 2 — Face Alignment using MediaPipe FaceMesh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python core/face_alignment.py --image photo.jpg
  python core/face_alignment.py --webcam
        """,
    )
    parser.add_argument("--image",   help="Path to image file")
    parser.add_argument("--webcam",  action="store_true")
    parser.add_argument("--weights", default=C.YOLO_WEIGHTS)
    args = parser.parse_args()

    if args.image:
        _demo_image(args.image, args.weights)
    elif args.webcam:
        _demo_webcam(args.weights)
    else:
        parser.print_help()
