import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from core.thermal import face_box, is_false_colour, to_heat

SCALE = {"black": (0, 0, 0), "blue": (255, 0, 0), "cyan": (255, 255, 0), "green": (0, 255, 0),
         "yellow": (0, 255, 255), "red": (0, 0, 255), "pink": (150, 120, 255), "white": (235, 220, 225)}


def picture():
    """A head with a cool outline, a hot centre and cold glasses."""
    img = np.zeros((400, 540, 3), np.uint8)
    for grow, colour in ((0, "blue"), (4, "green"), (8, "yellow"), (12, "red"), (22, "white")):
        cv2.ellipse(img, (270, 200), (90 - grow, 130 - grow), 0, 0, 360, SCALE[colour], -1)
    img[170:200, 170:370] = 0
    return img


def test_heat_rises_along_the_colour_scale():
    strip = np.array([list(SCALE.values())], np.uint8)
    heat = to_heat(strip)[0].astype(int)
    assert (np.diff(heat) > 0).all(), heat


def test_recognises_thermal_pictures_only():
    assert is_false_colour(picture())
    assert not is_false_colour(np.full((200, 200, 3), 120, np.uint8))
    assert not is_false_colour(cv2.cvtColor(picture(), cv2.COLOR_BGR2GRAY))


def test_glasses_do_not_split_the_face():
    x1, y1, x2, y2 = face_box(to_heat(picture()))
    assert x1 <= 195 and x2 >= 345 and y1 <= 80 and y2 >= 300


def test_empty_picture():
    assert face_box(np.zeros((100, 100), np.uint8)) is None
