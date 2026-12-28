"""
core/thermal.py
===============
Reads false-colour thermal pictures: black background, then blue, green, yellow,
red and white from cool to hot.

Ordinary greyscale conversion scrambles these: green comes out brighter than red,
although red is hotter. Here each colour becomes its place on the colour scale.
Values are relative within a picture, not degrees.
"""

from typing import Optional, Tuple

import cv2
import numpy as np


def is_false_colour(img: np.ndarray) -> bool:
    """True for a colour thermal picture on a black background."""
    if img.ndim != 3 or img.shape[2] < 3 or img.dtype != np.uint8:
        return False
    small = cv2.resize(img[:, :, :3], (96, 96), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    warm = v > 40
    background = (v < 16).mean()
    if not 0.05 < warm.mean() < 0.80 or background < 0.15:
        return False
    # The outline of the face runs through the cool colours of the scale
    cool = ((s > 130) & (v > 60) & (h > 35) & (h < 135)).sum() / warm.sum()
    hot = (warm & (v > 200) & ((s < 60) | ((s > 130) & ((h < 12) | (h > 165))))).sum() / warm.sum()
    return bool(cool > 0.02 or (background > 0.40 and cool > 0.002 and hot > 0.60))


def to_heat(img: np.ndarray) -> np.ndarray:
    """False colour -> one channel, 0 (coolest) to 255 (hottest)."""
    hsv = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
    h = np.where(h > 150, 0, h)                          # both ends of the hue circle are red
    heat = 0.66 * (1 - np.clip(h, 0, 125) / 125)         # blue -> red
    heat = np.where(h > 95, heat + 0.10 * v, heat)       # black -> blue
    pale = (v > 0.6) & ((s < 0.35) | (h < 12))           # red -> pink -> white
    heat = np.where(pale, 0.66 + 0.34 * (1 - s), heat)
    heat = np.where(v < 0.12, 0, heat)
    return (np.clip(heat, 0, 1) * 255).astype(np.uint8)


def face_box(heat: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Box from hair to chin around the largest warm shape, as (x1, y1, x2, y2)."""
    H, W = heat.shape
    mask = (heat > 12).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Glasses are cold and cut the face in two, so join pieces above each other
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(3, H // 7), max(3, W // 60)), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    if n < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < 0.02 * H * W:
        return None
    shape = labels == best
    top, height = stats[best, cv2.CC_STAT_TOP], stats[best, cv2.CC_STAT_HEIGHT]

    # Head width: typical width of the upper part, which leaves out neck and shoulders
    rows = np.arange(top + int(0.15 * height), top + max(int(0.60 * height), 2))
    edges = [(np.flatnonzero(shape[r])[[0, -1]]) for r in rows if shape[r].any()]
    if not edges:
        return None
    left, right = np.median(np.array(edges), axis=0)
    width = right - left
    if width < 12:
        return None
    pad = 0.06 * width
    bottom = min(top + height, top + 1.45 * width)
    return (int(max(0, left - pad)), int(max(0, top)), int(min(W, right + pad)), int(min(H, bottom)))
