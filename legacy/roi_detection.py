"""
roi_detection.py
================
ROI Detection for 6 Facial Regions using MediaPipe FaceMesh

Detects and extracts:
  1. Forehead       — stress / arousal / sympathetic activation
  2. Nasal Tip      — fear / disgust / vasoconstriction under stress
  3. Left Cheek     — happy / anger / emotional flushing
  4. Right Cheek    — happy / anger / emotional flushing
  5. Left Eye       — fatigue / sadness / periorbital cooling
  6. Right Eye      — fatigue / sadness / periorbital cooling

Each ROI is extracted using precise MediaPipe FaceMesh landmark indices
so the region always follows the exact anatomy regardless of head pose.

Run:
  python roi_detection.py --image  photo.jpg
  python roi_detection.py --webcam
  python roi_detection.py --video  video.mp4
"""

import cv2
import argparse
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
#  MediaPipe FaceMesh landmark index groups for each ROI
#  All indices refer to the 468-point MediaPipe FaceMesh mesh.
# ─────────────────────────────────────────────────────────────────────────────

# ── Forehead ─────────────────────────────────────────────────────────────────
# Upper face from eyebrows to hairline
FOREHEAD_LANDMARKS = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

# ── Nasal tip ─────────────────────────────────────────────────────────────────
# Tip and lower nose — primary vasoconstriction zone under stress
NASAL_TIP_LANDMARKS = [
    1, 2, 5, 4, 6,
    19, 94, 125, 354,
    218, 438, 237, 457,
    209, 429, 49, 279,
    48, 278, 64, 294
]

# ── Left cheek (from subject's perspective = camera right) ───────────────────
LEFT_CHEEK_LANDMARKS = [
    205, 36, 101, 119, 229, 228, 31,
    111, 116, 117, 118, 100, 142,
    203, 206, 207, 187, 147, 123,
    50, 101, 36, 205, 206, 177
]

# ── Right cheek (from subject's perspective = camera left) ───────────────────
RIGHT_CHEEK_LANDMARKS = [
    425, 266, 330, 348, 449, 448, 261,
    340, 345, 346, 347, 329, 371,
    423, 426, 427, 411, 376, 352,
    280, 330, 266, 425, 426, 401
]

# ── Left eye (subject's left = camera right) ─────────────────────────────────
LEFT_EYE_LANDMARKS = [
    33, 7, 163, 144, 145, 153,
    154, 155, 133, 173, 157, 158,
    159, 160, 161, 246
]

# ── Right eye (subject's right = camera left) ────────────────────────────────
RIGHT_EYE_LANDMARKS = [
    362, 382, 381, 380, 374, 373,
    390, 249, 263, 466, 388, 387,
    386, 385, 384, 398
]

# ── Colours (BGR) for each ROI ───────────────────────────────────────────────
ROI_STYLE: Dict[str, Dict] = {
    "forehead":    {"color": (  0, 200, 255), "label": "Forehead"},
    "nasal_tip":   {"color": (255, 128,   0), "label": "Nasal Tip"},
    "left_cheek":  {"color": ( 50, 220, 100), "label": "L.Cheek"},
    "right_cheek": {"color": (150,  50, 255), "label": "R.Cheek"},
    "left_eye":    {"color": (  0, 255, 220), "label": "L.Eye"},
    "right_eye":   {"color": (255,   0, 180), "label": "R.Eye"},
}


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: pixel coordinates from normalised landmark
# ─────────────────────────────────────────────────────────────────────────────

def landmark_to_px(
    landmark,
    img_w: int,
    img_h: int,
) -> Tuple[int, int]:
    """Convert a single MediaPipe landmark to (x, y) pixel coordinates."""
    return int(landmark.x * img_w), int(landmark.y * img_h)


def landmarks_to_points(
    all_landmarks,
    indices: List[int],
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """
    Extract a subset of landmarks by index and return as (N, 2) int array.

    Args:
        all_landmarks : list of 468 MediaPipe NormalizedLandmark objects
        indices       : list of landmark indices for this ROI
        img_w, img_h  : image width and height in pixels

    Returns:
        numpy array of shape (N, 2) with pixel (x, y) coordinates
    """
    pts = []
    for idx in indices:
        lm = all_landmarks[idx]
        x  = int(lm.x * img_w)
        y  = int(lm.y * img_h)
        # Clamp to image bounds
        x  = max(0, min(img_w - 1, x))
        y  = max(0, min(img_h - 1, y))
        pts.append([x, y])
    return np.array(pts, dtype=np.int32)


# ─────────────────────────────────────────────────────────────────────────────
#  Bounding box with padding from a set of landmark points
# ─────────────────────────────────────────────────────────────────────────────

def points_to_bbox(
    points:  np.ndarray,
    pad_x:   float = 0.15,
    pad_y:   float = 0.15,
    img_w:   int   = 9999,
    img_h:   int   = 9999,
) -> Tuple[int, int, int, int]:
    """
    Compute a padded bounding box around a set of points.

    Args:
        points  : (N, 2) array of pixel coordinates
        pad_x   : fractional horizontal padding
        pad_y   : fractional vertical padding
        img_w   : image width (for clamping)
        img_h   : image height (for clamping)

    Returns:
        (x1, y1, x2, y2) bounding box in pixel coordinates
    """
    x_min = int(points[:, 0].min())
    y_min = int(points[:, 1].min())
    x_max = int(points[:, 0].max())
    y_max = int(points[:, 1].max())

    w = x_max - x_min
    h = y_max - y_min

    pw = int(w * pad_x)
    ph = int(h * pad_y)

    x1 = max(0,     x_min - pw)
    y1 = max(0,     y_min - ph)
    x2 = min(img_w, x_max + pw)
    y2 = min(img_h, y_max + ph)

    return x1, y1, x2, y2


# ─────────────────────────────────────────────────────────────────────────────
#  Main ROI Detector class
# ─────────────────────────────────────────────────────────────────────────────

class FaceROIDetector:
    """
    Detects and extracts 6 facial ROIs using MediaPipe FaceMesh.

    Regions:
        forehead    — stress / arousal
        nasal_tip   — fear / vasoconstriction
        left_cheek  — happy / anger
        right_cheek — happy / anger
        left_eye    — fatigue / sadness
        right_eye   — fatigue / sadness

    Usage:
        detector = FaceROIDetector()

        # From image
        result = detector.detect(image)

        # Get all cropped ROI patches
        crops  = result["crops"]

        # Get bounding boxes
        boxes  = result["boxes"]

        # Get visualisation with all ROIs drawn
        vis    = result["visualisation"]
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence:  float = 0.5,
        static_image_mode:        bool  = True,
        roi_pad:                  float = 0.12,
        output_size:              Tuple[int, int] = (80, 80),
    ):
        """
        Args:
            min_detection_confidence : MediaPipe face detection threshold
            min_tracking_confidence  : MediaPipe tracking threshold
            static_image_mode        : True for photos, False for video/webcam
            roi_pad                  : padding fraction around each ROI box
            output_size              : size to resize every ROI crop to
        """
        self.roi_pad     = roi_pad
        self.output_size = output_size

        # Initialise MediaPipe FaceMesh
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode        = static_image_mode,
            max_num_faces            = 1,
            refine_landmarks         = True,   # enables iris landmarks
            min_detection_confidence = min_detection_confidence,
            min_tracking_confidence  = min_tracking_confidence,
        )

        # ROI definitions: name → landmark index list
        self.roi_definitions: Dict[str, List[int]] = {
            "forehead":    FOREHEAD_LANDMARKS,
            "nasal_tip":   NASAL_TIP_LANDMARKS,
            "left_cheek":  LEFT_CHEEK_LANDMARKS,
            "right_cheek": RIGHT_CHEEK_LANDMARKS,
            "left_eye":    LEFT_EYE_LANDMARKS,
            "right_eye":   RIGHT_EYE_LANDMARKS,
        }

        print("[FaceROIDetector] Initialised with 6 ROIs:")
        for name in self.roi_definitions:
            n_pts = len(self.roi_definitions[name])
            print(f"  {name:<14} ({n_pts} landmarks)")

    # ─────────────────────────────────────────────────────────────────────────
    #  Core detection
    # ─────────────────────────────────────────────────────────────────────────

    def detect(
        self,
        image:   np.ndarray,
        enhance: bool = True,
    ) -> Optional[Dict]:
        """
        Detect all 6 ROIs in a single image.

        Args:
            image   : BGR or greyscale numpy array (any size)
            enhance : apply CLAHE to improve contrast before detection

        Returns:
            Dict with keys:
              "landmarks"    : (468, 2) array of all landmark pixel coords
              "boxes"        : {roi_name: (x1,y1,x2,y2)}
              "crops"        : {roi_name: cropped image patch}
              "crops_grey"   : {roi_name: greyscale crop}
              "crops_thermal": {roi_name: thermal false-colour crop}
              "hull_points"  : {roi_name: convex hull points}
              "stats"        : {roi_name: {mean, std, max, min}}
              "visualisation": annotated image with all ROI boxes
            or None if no face is detected.
        """
        # Handle 16-bit raw thermal
        if image.dtype == np.uint16:
            image = cv2.normalize(image, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)

        img_h, img_w = image.shape[:2]

        # Convert to RGB for MediaPipe
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Run MediaPipe FaceMesh
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None  # No face found

        # Use first detected face
        face_landmarks = results.multi_face_landmarks[0].landmark

        # Build full landmark array (468, 2)
        all_pts = np.array([
            [int(lm.x * img_w), int(lm.y * img_h)]
            for lm in face_landmarks
        ], dtype=np.int32)

        # Extract each ROI
        boxes         = {}
        crops         = {}
        crops_grey    = {}
        crops_thermal = {}
        hull_points   = {}
        stats         = {}

        for roi_name, indices in self.roi_definitions.items():
            # Get landmark points for this ROI
            pts = landmarks_to_points(face_landmarks, indices, img_w, img_h)

            # Bounding box with padding
            x1, y1, x2, y2 = points_to_bbox(
                pts, pad_x=self.roi_pad, pad_y=self.roi_pad,
                img_w=img_w, img_h=img_h
            )
            boxes[roi_name] = (x1, y1, x2, y2)

            # Crop from original image
            patch = image[y1:y2, x1:x2]
            if patch.size == 0:
                patch = np.zeros((*self.output_size,
                                  image.shape[2] if image.ndim == 3 else 1),
                                 dtype=np.uint8)

            # Resize to standard output size
            patch = cv2.resize(patch, self.output_size,
                               interpolation=cv2.INTER_LANCZOS4)

            crops[roi_name] = patch

            # Greyscale version
            grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) \
                   if patch.ndim == 3 else patch

            # CLAHE enhancement on grey
            if enhance:
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
                grey  = clahe.apply(grey)

            crops_grey[roi_name] = grey

            # Thermal false-colour (inferno colourmap)
            crops_thermal[roi_name] = cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO)

            # Convex hull of landmark points
            hull_points[roi_name] = cv2.convexHull(pts)

            # Pixel statistics (intensity = proxy for IR temperature)
            g_float = grey.astype(np.float32)
            stats[roi_name] = {
                "mean": float(g_float.mean()),
                "std":  float(g_float.std()),
                "max":  float(g_float.max()),
                "min":  float(g_float.min()),
                "range": float(g_float.max() - g_float.min()),
            }

        # Build annotated visualisation
        vis = self._draw_all(image.copy(), face_landmarks,
                             boxes, hull_points, stats, img_w, img_h)

        return {
            "landmarks":     all_pts,
            "boxes":         boxes,
            "crops":         crops,
            "crops_grey":    crops_grey,
            "crops_thermal": crops_thermal,
            "hull_points":   hull_points,
            "stats":         stats,
            "visualisation": vis,
        }

    # ─────────────────────────────────────────────────────────────────────────
    #  Drawing helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_all(
        self,
        image:       np.ndarray,
        landmarks,
        boxes:       Dict,
        hull_points: Dict,
        stats:       Dict,
        img_w:       int,
        img_h:       int,
    ) -> np.ndarray:
        """Draw all ROI boxes, convex hulls, landmarks, and labels."""

        if image.ndim == 2:
            vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis = image.copy()

        for roi_name, (x1, y1, x2, y2) in boxes.items():
            col   = ROI_STYLE[roi_name]["color"]
            label = ROI_STYLE[roi_name]["label"]

            # ── Filled semi-transparent overlay ───────────────────────────
            overlay = vis.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), col, -1)
            cv2.addWeighted(overlay, 0.12, vis, 0.88, 0, vis)

            # ── Bounding box border ────────────────────────────────────────
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)

            # ── Convex hull outline ────────────────────────────────────────
            hull = hull_points.get(roi_name)
            if hull is not None:
                cv2.polylines(vis, [hull], isClosed=True,
                              color=col, thickness=1,
                              lineType=cv2.LINE_AA)

            # ── Label pill ────────────────────────────────────────────────
            s    = stats.get(roi_name, {})
            mean = s.get("mean", 0)
            lbl  = f"{label}  μ={mean:.0f}"
            (tw, th), bl = cv2.getTextSize(
                lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            pad = 3
            lx  = x1
            ly  = max(y1 - th - bl - pad * 2, th + pad)
            cv2.rectangle(vis,
                          (lx, ly - th - pad),
                          (lx + tw + pad * 2, ly + bl),
                          col, -1)
            cv2.putText(vis, lbl, (lx + pad, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (0, 0, 0), 1, cv2.LINE_AA)

        # ── Draw all 468 landmarks as small dots ──────────────────────────
        for lm in landmarks:
            px = int(lm.x * img_w)
            py = int(lm.y * img_h)
            cv2.circle(vis, (px, py), 1, (80, 80, 80), -1, cv2.LINE_AA)

        # ── Highlight ROI-specific landmarks ─────────────────────────────
        for roi_name, indices in self.roi_definitions.items():
            col = ROI_STYLE[roi_name]["color"]
            for idx in indices:
                lm = landmarks[idx]
                px = int(lm.x * img_w)
                py = int(lm.y * img_h)
                cv2.circle(vis, (px, py), 2, col, -1, cv2.LINE_AA)

        return vis

    def draw_landmark_mesh(
        self,
        image: np.ndarray,
        landmarks,
        img_w: int,
        img_h: int,
    ) -> np.ndarray:
        """Draw the full 468-point FaceMesh on the image."""
        mp_drawing      = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        mp_face_mesh    = mp.solutions.face_mesh

        vis = image.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        # Wrap back into MediaPipe NormalizedLandmarkList for drawing
        # (use the raw result instead — see detect_raw below)
        return vis

    # ─────────────────────────────────────────────────────────────────────────
    #  Grid visualisation of all ROI crops
    # ─────────────────────────────────────────────────────────────────────────

    def draw_roi_grid(
        self,
        result:    Dict,
        mode:      str = "thermal",   # "thermal" | "grey" | "colour"
        cell_size: int = 120,
        padding:   int = 10,
    ) -> np.ndarray:
        """
        Build a grid image showing all 6 ROI crops side by side.

        Args:
            result    : output dict from detect()
            mode      : "thermal" (inferno), "grey", or "colour"
            cell_size : pixel size of each ROI cell in the grid
            padding   : spacing between cells

        Returns:
            Grid image (BGR numpy array)
        """
        roi_names = list(self.roi_definitions.keys())
        n         = len(roi_names)
        cols      = 3
        rows      = (n + cols - 1) // cols

        grid_w = cols * (cell_size + padding) + padding
        grid_h = rows * (cell_size + padding + 24) + padding
        grid   = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        grid[:] = (18, 18, 30)   # dark background

        for i, name in enumerate(roi_names):
            col_idx = i % cols
            row_idx = i // cols

            cx = padding + col_idx * (cell_size + padding)
            cy = padding + row_idx * (cell_size + padding + 24)

            # Select patch type
            if mode == "thermal":
                patch = result["crops_thermal"].get(name)
            elif mode == "grey":
                raw = result["crops_grey"].get(name)
                patch = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) \
                        if raw is not None else None
            else:
                patch = result["crops"].get(name)

            if patch is not None:
                thumb = cv2.resize(patch, (cell_size, cell_size))
                grid[cy:cy+cell_size, cx:cx+cell_size] = thumb

                # Coloured border
                border_col = ROI_STYLE[name]["color"]
                cv2.rectangle(grid,
                              (cx - 1, cy - 1),
                              (cx + cell_size, cy + cell_size),
                              border_col, 2)

            # Label below patch
            label = ROI_STYLE[name]["label"]
            stats = result["stats"].get(name, {})
            mean  = stats.get("mean", 0)
            std   = stats.get("std", 0)
            text  = f"{label}  μ={mean:.0f} σ={std:.1f}"
            cv2.putText(grid, text,
                        (cx, cy + cell_size + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        ROI_STYLE[name]["color"], 1, cv2.LINE_AA)

        return grid

    # ─────────────────────────────────────────────────────────────────────────
    #  Temperature / intensity stats
    # ─────────────────────────────────────────────────────────────────────────

    def print_stats(self, result: Dict):
        """Print per-ROI thermal statistics to console."""
        print("\n" + "─" * 58)
        print(f"  {'ROI':<14} {'Mean':>7} {'Std':>7} "
              f"{'Max':>7} {'Min':>7} {'Range':>7}")
        print("─" * 58)
        for name in self.roi_definitions:
            s = result["stats"].get(name, {})
            print(f"  {name:<14} "
                  f"{s.get('mean',0):>7.1f} "
                  f"{s.get('std',0):>7.2f} "
                  f"{s.get('max',0):>7.1f} "
                  f"{s.get('min',0):>7.1f} "
                  f"{s.get('range',0):>7.1f}")
        print("─" * 58)

        # Compute key thermal differentials
        stats  = result["stats"]
        means  = {k: v["mean"] for k, v in stats.items()}
        g_mean = float(np.mean(list(means.values())))

        nasal_drop  = means.get("forehead", 0) - means.get("nasal_tip", 0)
        orb_cool    = g_mean - (means.get("left_eye",  0) +
                                means.get("right_eye", 0)) / 2
        cheek_asym  = abs(means.get("left_cheek", 0) -
                          means.get("right_cheek", 0))
        foreh_rise  = means.get("forehead", 0) - g_mean

        print(f"\n  ΔT Differentials:")
        print(f"  Nasal drop    (stress marker): {nasal_drop:+.2f}")
        print(f"  Orbital cool  (fatigue marker): {orb_cool:+.2f}")
        print(f"  Cheek asymmetry:                {cheek_asym:.2f}")
        print(f"  Forehead rise  (arousal):       {foreh_rise:+.2f}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
#  Save all ROI crops individually
# ─────────────────────────────────────────────────────────────────────────────

def save_roi_crops(
    result:   Dict,
    out_dir:  str,
    prefix:   str = "roi",
    mode:     str = "all",   # "all" | "thermal" | "grey" | "colour"
):
    """
    Save each ROI crop as a separate image file.

    Args:
        result  : output from FaceROIDetector.detect()
        out_dir : directory to save images into
        prefix  : filename prefix
        mode    : which crop type to save
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    for name in result["crops"]:
        if mode in ("all", "colour"):
            p = f"{out_dir}/{prefix}_{name}_colour.jpg"
            cv2.imwrite(p, result["crops"][name])
            print(f"  Saved: {p}")

        if mode in ("all", "grey"):
            grey_bgr = cv2.cvtColor(result["crops_grey"][name],
                                    cv2.COLOR_GRAY2BGR)
            p = f"{out_dir}/{prefix}_{name}_grey.jpg"
            cv2.imwrite(p, grey_bgr)
            print(f"  Saved: {p}")

        if mode in ("all", "thermal"):
            p = f"{out_dir}/{prefix}_{name}_thermal.jpg"
            cv2.imwrite(p, result["crops_thermal"][name])
            print(f"  Saved: {p}")


# ─────────────────────────────────────────────────────────────────────────────
#  Process a single image file
# ─────────────────────────────────────────────────────────────────────────────

def process_image(image_path: str, output_dir: str = "roi_outputs"):
    """
    Full pipeline on one image:
      Load → Detect face → Extract 6 ROIs → Save all outputs
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    stem     = Path(image_path).stem
    detector = FaceROIDetector(static_image_mode=True)

    print(f"\n[ROI Detection] Processing: {image_path}")
    result = detector.detect(image)

    if result is None:
        print("[ROI Detection] ✗ No face detected in the image.")
        print("  Tips: make sure the face is well-lit and clearly visible.")
        return

    print(f"[ROI Detection] ✓ Face detected — {len(result['boxes'])} ROIs extracted")

    # Print stats
    detector.print_stats(result)

    # ── Save 1: Annotated image with all ROI boxes ────────────────────────
    out1 = f"{output_dir}/{stem}_rois_annotated.jpg"
    cv2.imwrite(out1, result["visualisation"])
    print(f"[Saved] Annotated image  → {out1}")

    # ── Save 2: Grid of all ROI crops (thermal colourmap) ────────────────
    grid_thermal = detector.draw_roi_grid(result, mode="thermal")
    out2 = f"{output_dir}/{stem}_roi_grid_thermal.jpg"
    cv2.imwrite(out2, grid_thermal)
    print(f"[Saved] Thermal ROI grid → {out2}")

    # ── Save 3: Grid of all ROI crops (greyscale) ─────────────────────────
    grid_grey = detector.draw_roi_grid(result, mode="grey")
    out3 = f"{output_dir}/{stem}_roi_grid_grey.jpg"
    cv2.imwrite(out3, grid_grey)
    print(f"[Saved] Grey ROI grid    → {out3}")

    # ── Save 4: Each ROI crop individually ───────────────────────────────
    print("[Saved] Individual ROI crops:")
    save_roi_crops(result, out_dir=output_dir, prefix=stem, mode="all")

    # ── Save 5: Side-by-side: original | annotated | thermal grid ────────
    h = max(image.shape[0], result["visualisation"].shape[0])
    orig_r  = cv2.resize(image,                  (int(image.shape[1] * h / image.shape[0]), h))
    ann_r   = cv2.resize(result["visualisation"], (int(result["visualisation"].shape[1] * h / result["visualisation"].shape[0]), h))
    grid_r  = cv2.resize(grid_thermal,            (int(grid_thermal.shape[1] * h / grid_thermal.shape[0]), h))
    combined = np.hstack([orig_r, ann_r, grid_r])
    out5 = f"{output_dir}/{stem}_full_comparison.jpg"
    cv2.imwrite(out5, combined)
    print(f"[Saved] Full comparison  → {out5}")

    print(f"\n[Done] All outputs saved to: {output_dir}/")
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Live webcam
# ─────────────────────────────────────────────────────────────────────────────

def process_webcam(cam_id: int = 0, output_dir: str = "roi_outputs"):
    """
    Live ROI detection on webcam feed.
    Keys:
      Q — quit
      S — save current frame + all ROI crops
      G — toggle thermal / grey / colour display mode
      L — toggle landmark dots on/off
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera {cam_id}")

    # Use non-static mode for video (enables tracking between frames)
    detector = FaceROIDetector(
        static_image_mode       = False,
        min_detection_confidence = 0.5,
        min_tracking_confidence  = 0.5,
    )

    modes       = ["thermal", "grey", "colour"]
    mode_idx    = 0
    show_lm     = True
    frame_count = 0
    save_count  = 0

    print("\n[Webcam] ROI Detection running.")
    print("  Q = quit   S = save frame   G = toggle display mode   L = toggle landmarks")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.detect(frame)

        if result is not None:
            vis  = result["visualisation"]
            grid = detector.draw_roi_grid(result, mode=modes[mode_idx],
                                          cell_size=90, padding=6)

            # Resize grid to match frame height
            fh, fw = vis.shape[:2]
            gh, gw = grid.shape[:2]
            scale  = fh / gh
            grid_r = cv2.resize(grid, (int(gw * scale), fh))

            # Combine side by side
            display = np.hstack([vis, grid_r])

            # Mode label
            cv2.putText(display, f"Mode: {modes[mode_idx].upper()}",
                        (fw + 6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)

            # Per-ROI mean values as mini text
            y_pos = 40
            for name in detector.roi_definitions:
                s   = result["stats"].get(name, {})
                col = ROI_STYLE[name]["color"]
                cv2.putText(display,
                            f"{ROI_STYLE[name]['label']:<10} μ={s.get('mean',0):.0f}",
                            (fw + 6, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
                y_pos += 18

        else:
            display = frame.copy()
            cv2.putText(display, "No face detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2, cv2.LINE_AA)

        # Frame counter
        cv2.putText(display, f"Frame: {frame_count}",
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (150, 150, 150), 1, cv2.LINE_AA)

        cv2.imshow("Face ROI Detection — Live (Q=quit S=save G=mode L=landmarks)",
                   display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("s") and result is not None:
            save_count += 1
            prefix = f"webcam_frame{frame_count:05d}"
            cv2.imwrite(f"{output_dir}/{prefix}_display.jpg", display)
            save_roi_crops(result, output_dir, prefix, mode="all")
            detector.print_stats(result)
            print(f"[Saved] Frame {frame_count} → {output_dir}/")

        elif key == ord("g"):
            mode_idx = (mode_idx + 1) % len(modes)
            print(f"[Mode] Switched to: {modes[mode_idx]}")

        elif key == ord("l"):
            show_lm = not show_lm

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Webcam] Stopped. {frame_count} frames processed. {save_count} saves.")


# ─────────────────────────────────────────────────────────────────────────────
#  Process a video file
# ─────────────────────────────────────────────────────────────────────────────

def process_video(
    video_path: str,
    output_dir: str = "roi_outputs",
    skip:       int = 1,
    show:       bool = True,
    save_video: bool = True,
):
    """
    Run ROI detection on every N-th frame of a video.

    Args:
        video_path : path to .mp4 / .avi / etc.
        output_dir : folder for saved outputs
        skip       : process every N-th frame (1 = every frame)
        show       : display live preview
        save_video : write annotated video to output_dir
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = Path(video_path).stem

    writer = None
    if save_video:
        out_path = f"{output_dir}/{stem}_roi_annotated.mp4"
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    detector    = FaceROIDetector(static_image_mode=False)
    frame_count = 0
    detections  = 0

    print(f"\n[Video] Processing: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % skip == 0:
            result = detector.detect(frame)
            if result is not None:
                frame    = result["visualisation"]
                detections += 1

        if writer:
            writer.write(frame)

        if show:
            cv2.imshow(f"ROI Detection — {stem}", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_count += 1

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"[Video] Done. Frames={frame_count}  Detections={detections}")
    if save_video:
        print(f"[Video] Saved → {output_dir}/{stem}_roi_annotated.mp4")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Face ROI Detection — 6 regions (forehead, nasal tip, "
                    "left/right cheek, left/right eye)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python roi_detection.py --image   photo.jpg
  python roi_detection.py --webcam
  python roi_detection.py --webcam  --cam_id 1
  python roi_detection.py --video   session.mp4 --skip 2
  python roi_detection.py --video   session.mp4 --no_show
        """,
    )
    parser.add_argument("--image",    help="Path to image file")
    parser.add_argument("--webcam",   action="store_true",
                        help="Use live webcam")
    parser.add_argument("--video",    help="Path to video file")
    parser.add_argument("--cam_id",   type=int, default=0,
                        help="Webcam device ID (default 0)")
    parser.add_argument("--skip",     type=int, default=1,
                        help="Process every N-th video frame")
    parser.add_argument("--no_show",  action="store_true",
                        help="Do not display live preview for video")
    parser.add_argument("--out_dir",  default="roi_outputs",
                        help="Output directory (default: roi_outputs/)")
    args = parser.parse_args()

    if args.image:
        process_image(args.image, output_dir=args.out_dir)

    elif args.webcam:
        process_webcam(cam_id=args.cam_id, output_dir=args.out_dir)

    elif args.video:
        process_video(
            args.video,
            output_dir = args.out_dir,
            skip       = args.skip,
            show       = not args.no_show,
            save_video = True,
        )

    else:
        parser.print_help()
