#!/usr/bin/env python3
"""
Sorts a flat folder of images into one folder per emotion.

    python organize_dataset.py my_dataset/thermal my_dataset/thermal_sorted

The emotion is read from the file name, and other spellings are understood
(anger -> angry, sadness -> sad). Images are copied, never moved.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

import config as C
from core.dataset import EXTS, emotion_from_filename


def organise(source: Path, destination: Path) -> Counter:
    if not source.is_dir():
        raise SystemExit(f"Folder not found: {source.resolve()}")
    count, skipped = Counter(), []
    for path in sorted(source.iterdir()):
        if path.suffix.lower() not in EXTS:
            continue
        emotion = emotion_from_filename(path.name)
        if emotion is None:
            skipped.append(path.name)
            continue
        folder = destination / emotion
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, folder / path.name)
        count[emotion] += 1
    for emotion in C.EMOTIONS:
        print(f"  {emotion:<10} {count[emotion]:>5}")
    print(f"  {'total':<10} {sum(count.values()):>5}")
    if skipped:
        print(f"\n  {len(skipped)} files have no known emotion in their name, such as {skipped[0]}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, default=Path("my_dataset/thermal"))
    parser.add_argument("destination", nargs="?", type=Path, default=Path("my_dataset/thermal_sorted"))
    args = parser.parse_args()
    organise(args.source, args.destination)
