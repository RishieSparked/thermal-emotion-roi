"""
analysis/drowsiness.py
======================
Signs of drowsiness from face landmarks, for an ordinary camera:

  eyes     share of recent frames with closed eyes (eye aspect ratio), and yawns
  head     share of recent frames with the head tipped forward
  thermal  cooling of the nose compared with the start, when a thermal picture is given

The weights in config.py are set by hand. They have not been checked against how tired
people say they are, so treat the score as a demonstration.
"""

from collections import deque
from typing import Dict, Optional

import numpy as np

import config as C

# Corner, two upper, corner, two lower (MediaPipe Face Mesh numbers)
EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
MOUTH = (78, 81, 311, 308, 402, 178)
FOREHEAD, NOSE, CHIN = 10, 1, 152


def aspect_ratio(p: np.ndarray) -> float:
    """Height over width of an eye or mouth: (|p2-p6| + |p3-p5|) / (2 |p1-p4|)"""
    width = np.linalg.norm(p[0] - p[3])
    if width < 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * width))


def eye_opening(points: np.ndarray) -> float:
    return float(np.mean([aspect_ratio(points[list(eye)]) for eye in EYES]))


def mouth_opening(points: np.ndarray) -> float:
    return aspect_ratio(points[list(MOUTH)])


def head_drop(points: np.ndarray) -> float:
    """Where the nose sits between forehead and chin. It moves down when the head tips forward."""
    axis = points[CHIN] - points[FOREHEAD]
    length = float(axis @ axis)
    return float((points[NOSE] - points[FOREHEAD]) @ axis / length) if length > 1e-6 else 0.5


class DrowsinessTracker:
    DEGREES_PER_UNIT = 200.0      # rough: 0.1 of the face length is about 20 degrees

    def __init__(self, window: int = 90, baseline: int = 30):
        self.closed, self.yawn, self.nod = (deque(maxlen=window) for _ in range(3))
        self.start = deque(maxlen=baseline)
        self.nose_start = deque(maxlen=baseline)

    def update(self, points: np.ndarray, nose_drop: Optional[float] = None) -> Dict[str, float]:
        """points: (468, 2) landmarks. nose_drop: forehead minus nose in a thermal picture, 0 to 255."""
        ear, mar, drop = eye_opening(points), mouth_opening(points), head_drop(points)
        if len(self.start) < self.start.maxlen:
            self.start.append(drop)
        degrees = (drop - float(np.median(self.start))) * self.DEGREES_PER_UNIT
        self.closed.append(ear < C.EAR_CLOSED)
        self.yawn.append(mar > C.MAR_YAWN)
        self.nod.append(degrees > C.NOD_DEGREES)

        parts = {"eyes": min(1.0, 2 * float(np.mean(self.closed)) + 2 * float(np.mean(self.yawn))),
                 "head": min(1.0, 2 * float(np.mean(self.nod)))}
        if nose_drop is not None:
            if len(self.nose_start) < self.nose_start.maxlen:
                self.nose_start.append(nose_drop)
            parts["thermal"] = float(np.clip((nose_drop - np.median(self.nose_start)) / 40, 0, 1))
        used = {k: C.DROWSY_WEIGHTS[k] for k in parts}
        return {"score": sum(parts[k] * w for k, w in used.items()) / sum(used.values()),
                "eye_opening": ear, "mouth_opening": mar, "head_degrees": degrees, **parts}
