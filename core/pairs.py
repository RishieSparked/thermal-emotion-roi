"""
core/pairs.py
=============
Matches each visible image with the thermal image of the same moment.

The two cameras' frames share a name apart from the first field:
    VI_IR_happy_roba1_1019.jpg   visible
    IR_IR_happy_roba1_1019.jpg   thermal
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import config as C
from core.dataset import EXTS, emotion_from_filename, merge_typos, person_from_filename


class Pair(NamedTuple):
    visible: Path
    thermal: Path
    label: int       # position in the list of emotions that load_pairs returns
    person: str
    clip: str


def moment(path: Path) -> str:
    """The part of the name that both cameras share."""
    return path.stem.rstrip(".").split("_", 1)[-1].lower()


def _images(root: Path) -> Dict[str, Path]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    return {moment(p): p for p in sorted(root.rglob("*")) if p.suffix.lower() in EXTS}


def load_pairs(visible_dir, thermal_dir, min_people: int = C.MIN_PEOPLE) -> Tuple[List[Pair], List[str]]:
    """
    All pairs, and the emotions they cover. An emotion with too few people is left
    out: a model can only be tested on it with people it has already seen.
    """
    visible, thermal = _images(visible_dir), _images(thermal_dir)
    found, people = [], defaultdict(set)
    for key in sorted(visible.keys() & thermal.keys()):
        emotion = emotion_from_filename(visible[key].name)
        if emotion is None:
            continue
        found.append((key, emotion, person_from_filename(visible[key].name)))
    same = merge_typos({f[2] for f in found})
    found = [(key, emotion, same[person]) for key, emotion, person in found]
    for _, emotion, person in found:
        people[emotion].add(person)

    print(f"\n[Pairs] {len(visible)} visible, {len(thermal)} thermal, {len(found)} matched")
    for e in C.EMOTIONS:
        n = len(people[e])
        count = sum(f[1] == e for f in found)
        print(f"  {e:<10} {count:>5} pairs, {n:>3} people{'' if n >= min_people else '   <-- left out, too few people'}")
    emotions = [e for e in C.EMOTIONS if len(people[e]) >= min_people]
    if len(emotions) < 2:
        raise ValueError(f"Need at least two emotions with {min_people} people each.")
    pairs = [Pair(visible[k], thermal[k], emotions.index(e), who, k.rsplit("_", 1)[0])
             for k, e, who in found if e in emotions]
    return pairs, emotions
