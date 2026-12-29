"""
core/preprocess.py
==================
The one way an image becomes a model input. Training and live prediction both
use this file, so the models always see the same kind of picture.
"""

import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config as C
from core.thermal import face_box, is_false_colour, to_heat

Box = Tuple[int, int, int, int]


def to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3]


def same_detail(face: np.ndarray) -> np.ndarray:
    """
    Gives every face the same sharpness, then the standard size. In this dataset the
    size of a thermal image depends on the emotion, so without this step a model can
    recognise the emotion from how sharp the picture is.
    """
    small = cv2.resize(face, (C.DETAIL_SIZE, C.DETAIL_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (C.ALIGNED_SIZE, C.ALIGNED_SIZE), interpolation=cv2.INTER_LINEAR)


class FacePreprocessor:
    """image -> aligned face -> feature vector"""

    CACHE = C.ROOT / ".cache" / "faces"

    def __init__(self, detector=None, aligner=None, roi_extractor=None, features=None):
        from core.face_detection import IRFaceDetector
        from core.face_alignment import FaceAligner
        from core.roi_extraction import ROIExtractor
        from core.feature_extraction import FeatureExtractor
        self.detector = detector or IRFaceDetector()
        self.aligner = aligner or FaceAligner()
        self.roi_extractor = roi_extractor or ROIExtractor()
        self.feature_extractor = features or FeatureExtractor()

    def faces(self, img: np.ndarray) -> List[Tuple[Box, np.ndarray]]:
        """Every face as (box, aligned face), largest first."""
        img = to_uint8_bgr(img)
        if is_false_colour(img):
            heat = to_heat(img)
            box = face_box(heat)
            if box is None:
                return []
            x1, y1, x2, y2 = box
            face = same_detail(heat[y1:y2, x1:x2])
            return [(box, cv2.cvtColor(face, cv2.COLOR_GRAY2BGR))]
        found = []
        for det in self.detector.detect(img):
            crop = self.detector.crop_face(img, det["box"])
            if crop.size:
                found.append((det["box"], same_detail(self._align(crop))))
        return found

    def _align(self, crop: np.ndarray) -> np.ndarray:
        """Aligns by the eyes, unless the landmarks are clearly wrong."""
        aligned, info = self.aligner.align_with_info(crop)
        if info["landmarks_found"]:
            eyes = (self.aligner.RIGHT_EYE_X - self.aligner.LEFT_EYE_X) * C.ALIGNED_SIZE / info["scale"]
            if abs(info["angle"]) > 35 or eyes < 0.18 * crop.shape[1]:
                return cv2.resize(crop, (C.ALIGNED_SIZE, C.ALIGNED_SIZE))
        return aligned

    def face(self, img: np.ndarray) -> np.ndarray:
        """Largest face, aligned. Uses the whole image if no face is found."""
        found = self.faces(img)
        if found:
            return found[0][1]
        img = to_uint8_bgr(img)
        if is_false_colour(img):
            img = cv2.cvtColor(to_heat(img), cv2.COLOR_GRAY2BGR)
        return same_detail(img)

    def face_from_file(self, path: Path) -> Optional[np.ndarray]:
        """Aligned face of an image file. Kept on disk, so later training runs skip this step."""
        info = Path(path).stat()
        key = f"{Path(path).resolve()}|{info.st_size}|{info.st_mtime_ns}|{C.YOLO_WEIGHTS}|{C.ALIGNED_SIZE}|{C.DETAIL_SIZE}|v3"
        cached = self.CACHE / f"{hashlib.sha1(key.encode()).hexdigest()}.png"
        if cached.exists():
            face = cv2.imread(str(cached), cv2.IMREAD_COLOR)
            if face is not None:
                return face
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        face = self.face(img)
        self.CACHE.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cached), face)
        return face

    def features(self, aligned: np.ndarray) -> np.ndarray:
        return self.feature_extractor.extract_all_rois(
            self.roi_extractor.extract_enhanced(aligned))
