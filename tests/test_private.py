import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

import config as C
import pipeline as app
from analysis.fatigue import FatigueScorer, SessionAnalyser


def test_private_mode_writes_numbers_only(tmp_path, monkeypatch):
    """Goes through the real image and video steps, with the face finder replaced."""
    monkeypatch.setattr(C, "OUTPUT_DIR", tmp_path / "out")
    face = np.random.default_rng(0).integers(0, 255, (C.ALIGNED_SIZE, C.ALIGNED_SIZE, 3), np.uint8)
    p = app.HumanMonitorPipeline.__new__(app.HumanMonitorPipeline)
    p.private, p.classifier, p.cnn, p.emotion_net, p.follow_drowsiness = True, "none", None, None, False
    p.roi_ex, p.feat_ex = app.ROIExtractor(), app.FeatureExtractor()
    p.scorer, p.session = FatigueScorer(), SessionAnalyser(patient_id="test")
    p.prep = type("Finder", (), {"faces": staticmethod(lambda img: [((0, 0, 40, 40), face)])})()
    p.landmark_ex = type("Points", (), {"extract": staticmethod(lambda img: None)})()
    p.detector = type("Crop", (), {"crop_face": staticmethod(lambda img, box: img)})()

    cv2.imwrite(str(tmp_path / "photo.png"), face)
    clip = cv2.VideoWriter(str(tmp_path / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for _ in range(6):
        clip.write(cv2.resize(face, (64, 64)))
    clip.release()
    p.process_image(str(tmp_path / "photo.png"))
    p.process_video(str(tmp_path / "clip.avi"))
    saved = sorted(f.name for f in (tmp_path / "out").rglob("*"))
    assert saved == ["clip_readings.csv", "photo_readings.csv"]
    assert len((tmp_path / "out" / "clip_readings.csv").read_text().splitlines()) == 3
