#!/usr/bin/env python3
"""
Finds the images, trains every model and writes the scores to outputs/RESULTS.md.

    python train_all.py                      # looks for the images by itself
    python train_all.py --data my_images     # one subfolder per emotion
    python train_all.py --skip-cnn           # SVM and Random Forest only, much quicker

On Windows, double-click TRAIN.bat instead.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import config as C
from core.dataset import EXTS, load_samples
from organize_dataset import organise

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "IR_System"          # the project folder this one was made from


def has_images(folder: Path) -> bool:
    return folder.is_dir() and any(p.suffix.lower() in EXTS for p in folder.iterdir())


def find_data() -> Path:
    """Prefers the unsorted originals, because an older sorting script skipped files."""
    ready = ROOT / "my_dataset" / "thermal_sorted"
    for raw in (ROOT / "my_dataset" / "thermal", OLD / "my_dataset" / "thermal"):
        if has_images(raw):
            print(f"Sorting the images in {raw}")
            organise(raw, ready)
            return ready
    for folder in (ready, OLD / "my_dataset" / "thermal_sorted"):
        if folder.is_dir():
            return folder
    raise SystemExit("No images found. Put them in my_dataset/thermal and run this again.")


def run(script: str, *args: str) -> bool:
    print(f"\n{'=' * 70}\n{script} {' '.join(args)}\n{'=' * 70}", flush=True)
    return subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT).returncode == 0


def write_results(samples, failed) -> Path:
    people = {e: {s.person for s in samples if s.label == i} for i, e in enumerate(C.EMOTIONS)}
    lines = [
        "# Results", "",
        f"{len(samples)} images of {len({s.person for s in samples})} people. "
        "Every score is on people the model did not see in training.", "",
        "| Model | Test images | Accuracy | Macro F1 |", "|---|---|---|---|",
    ]
    for name, label in (("svm", "SVM"), ("rf", "Random Forest"), ("ResNet18", "ResNet18")):
        path = C.OUTPUT_DIR / f"{name}_scores.json"
        if name not in failed and path.exists():
            s = json.loads(path.read_text())
            lines.append(f"| {label} | {s['test_images']} | {s['accuracy']:.1%} | {s['macro_f1']:.1%} |")
    lines += ["", "SVM and Random Forest are scored over five rounds that together test every image. "
              "ResNet18 is scored once, on one group of people.", "",
              "| Emotion | Images | People |", "|---|---|---|"]
    lines += [f"| {e} | {sum(s.label == i for s in samples)} | {len(people[e])} |" for i, e in enumerate(C.EMOTIONS)]
    few = [e for e in C.EMOTIONS if len(people[e]) < 5]
    if few:
        lines += ["", f"Too few people to judge fairly: {', '.join(few)}."]
    if failed:
        lines += ["", f"Did not finish: {', '.join(failed)}."]
    out = C.OUTPUT_DIR / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="Folder with one subfolder per emotion")
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--epochs", type=int, default=C.CNN_EPOCHS)
    args = parser.parse_args()

    start = time.time()
    data = (args.data or find_data()).resolve()
    print(f"Using {data}")
    samples = load_samples(data)
    for weights in ("yolov8n.pt", "yolov8n-face.pt"):     # saves downloading them again
        if (OLD / weights).exists() and not (ROOT / weights).exists():
            shutil.copy2(OLD / weights, ROOT / weights)

    failed = []
    if not run("models/classical_ml.py", "--train", str(data)):
        failed += ["svm", "rf"]
    if not args.skip_cnn and not run("models/cnn_models.py", "--train", str(data), "--arch", "ResNet18",
                                     "--epochs", str(args.epochs)):
        failed.append("ResNet18")

    out = write_results(samples, failed)
    print(f"\n{out.read_text(encoding='utf-8')}\nFinished in {(time.time() - start) / 60:.0f} minutes. Saved to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
