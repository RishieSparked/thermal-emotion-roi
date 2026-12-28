"""
core/preprocess.py
==================
The one way an image becomes a model input. Training and live prediction both
use this file, so the models always see the same kind of picture.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config as C


def to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3]


class FacePreprocessor:
    """image -> aligned face -> feature vector"""

    def __init__(self, detector=None, aligner=None, roi_extractor=None, features=None):
        from core.face_detection import IRFaceDetector
        from core.face_alignment import FaceAligner
        from core.roi_extraction import ROIExtractor
        from core.feature_extraction import FeatureExtractor
        self.detector = detector or IRFaceDetector()
        self.aligner = aligner or FaceAligner()
        self.roi_extractor = roi_extractor or ROIExtractor()
        self.feature_extractor = features or FeatureExtractor()

    def face(self, img: np.ndarray) -> np.ndarray:
        """Largest face, aligned. Uses the whole image if no face is found."""
        img = to_uint8_bgr(img)
        found = self.detector.detect_largest(img)
        if found:
            crop = self.detector.crop_face(img, found["box"])
            if crop.size:
                return self.aligner.align(crop)
        return cv2.resize(img, (C.ALIGNED_SIZE, C.ALIGNED_SIZE))

    def face_from_file(self, path: Path) -> Optional[np.ndarray]:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return None if img is None else self.face(img)

    def features(self, aligned: np.ndarray) -> np.ndarray:
        return self.feature_extractor.extract_all_rois(
            self.roi_extractor.extract_enhanced(aligned))
