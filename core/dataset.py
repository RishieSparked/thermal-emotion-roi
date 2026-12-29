"""
core/dataset.py
===============
Labels, people and train/test splits, shared by every training script.

The images are video frames named like  IR_IR_<emotion>_<clip>_<frame>.jpg
where <clip> is a person's name plus a short emotion code and a number.
Frames of one clip are nearly identical, so a random split puts almost the same
picture in both training and test sets. Every split here is by person instead.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

import numpy as np

import config as C

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Other spellings used by the dataset for the labels in config.EMOTIONS
ALIASES = {
    "anger": "angry", "sadness": "sad", "happiness": "happy",
    "surprised": "surprise", "disgusted": "disgust", "afraid": "fear",
}

# Emotion codes that end a clip name, longest first
CODES = {
    "neutral":  ["neutral", "neu", "ne"],
    "happy":    ["happy", "ha", "h"],
    "sad":      ["sadness", "sad", "ss", "sa", "s"],
    "angry":    ["angry", "anger", "a", "an"],
    "fear":     ["fear", "fe", "s", "f"],
    "disgust":  ["disgust", "dis", "di", "d"],
    "surprise": ["surprise", "sup", "su", "s"],
}


class Sample(NamedTuple):
    path: Path
    label: int
    person: str


def canonical(name: str) -> Optional[str]:
    """'Anger' -> 'angry'. None if it is not one of config.EMOTIONS."""
    name = name.strip().lower()
    name = ALIASES.get(name, name)
    return name if name in C.EMOTIONS else None


def emotion_from_filename(filename: str) -> Optional[str]:
    """Reads the emotion field of a file name, not any part of the text."""
    for part in Path(filename).stem.split("_"):
        emotion = canonical(part)
        if emotion:
            return emotion
    return None


def person_from_filename(filename: str) -> str:
    """'IR_IR_happy_anha2_1019.jpg' -> 'an'. Falls back to the clip name."""
    parts = Path(filename).stem.split("_")
    where = next((i for i, p in enumerate(parts) if canonical(p)), None)
    if where is None or where + 1 >= len(parts):
        return Path(filename).stem.lower()
    clip = parts[where + 1].lower().split()[0]
    clip = re.sub(r"(\d+[a-z]*|vx)$", "", clip)
    for code in CODES[canonical(parts[where])]:
        if clip.endswith(code) and len(clip) > len(code) + 1:
            return clip[: -len(code)]
    return clip


def merge_typos(names: Iterable[str]) -> Dict[str, str]:
    """
    Joins names of five letters or more that have the same letters in another order.
    A misspelt name would otherwise count as a new person, on both sides of a split.
    """
    seen: Dict[str, str] = {}
    out = {}
    for name in sorted(names):
        key = "".join(sorted(name)) if len(name) >= 5 else name
        out[name] = seen.setdefault(key, name)
    return out


def read_people(root: Path) -> Dict[str, str]:
    """
    People listed in root/people.csv, for datasets whose file names do not say who is
    in the picture. Two columns: file (such as happy/001.png) and person.
    """
    table = Path(root) / "people.csv"
    if not table.exists():
        return {}
    with open(table, newline="", encoding="utf-8-sig") as f:
        return {row["file"].replace("\\", "/").strip(): row["person"].strip() for row in csv.DictReader(f)}


def load_samples(root, max_per_cls: Optional[int] = None) -> List[Sample]:
    """Finds root/<emotion>/*.jpg. Labels always follow config.EMOTIONS."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    samples, count, people = [], defaultdict(int), read_people(root)
    for folder in sorted(d for d in root.iterdir() if d.is_dir()):
        emotion = canonical(folder.name)
        if emotion is None:
            print(f"[Dataset] Skipping folder '{folder.name}': not in config.EMOTIONS")
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
        for p in files[:max_per_cls]:
            name = f"{folder.name}/{p.name}"
            if people and name not in people:
                raise ValueError(f"{name} is not listed in people.csv")
            samples.append(Sample(p, C.EMOTION_IDX[emotion], people.get(name) or person_from_filename(p.name)))
            count[emotion] += 1
    if not samples:
        raise ValueError(f"No images found in {root}")
    if not people:
        same = merge_typos({s.person for s in samples})
        samples = [s._replace(person=same[s.person]) for s in samples]
    summarise(samples)
    missing = [e for e in C.EMOTIONS if not count[e]]
    if len(count) < 2:
        raise ValueError("Need images of at least two emotions.")
    if missing:
        print(f"[Dataset] No images for: {', '.join(missing)}. These are not trained or scored.")
    return samples


def summarise(samples: List[Sample]) -> None:
    people: Dict[str, set] = defaultdict(set)
    count = defaultdict(int)
    for s in samples:
        emotion = C.EMOTIONS[s.label]
        people[emotion].add(s.person)
        count[emotion] += 1
    print(f"\n[Dataset] {len(samples)} images of {len({s.person for s in samples})} people")
    for e in C.EMOTIONS:
        note = "   <-- too few people to test fairly" if len(people[e]) < 5 else ""
        print(f"  {e:<10} {count[e]:>5} images, {len(people[e]):>3} people{note}")


def folds_by_person(samples: List[Sample], k: int = 5, seed: int = 42
                    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """k (train, test) index pairs. Nobody appears on both sides of a pair."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([s.label for s in samples])
    who = np.array([s.person for s in samples])
    k = min(k, len(set(who)))
    if k < 2:
        raise ValueError("Need images of at least two people to split by person.")
    folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed)
                 .split(np.zeros(len(y)), y, who))
    for train, test in folds:
        assert not set(who[train]) & set(who[test]), "a person is in train and test"
    return folds


def three_way_split(samples: List[Sample], seed: int = 42
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train, validation and test indices with different people in each."""
    rest, test = folds_by_person(samples, 5, seed)[0]
    inner = [samples[i] for i in rest]
    train, val = folds_by_person(inner, 5, seed)[0]
    return rest[train], rest[val], test
