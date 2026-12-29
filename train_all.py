#!/usr/bin/env python3
"""
Finds the images, trains every model and writes the scores to outputs/RESULTS.md.

    python train_all.py                      # looks for the images by itself
    python train_all.py --data my_images     # one subfolder per emotion
    python train_all.py --skip-cnn           # no ResNet18, much quicker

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


def find_visible(data: Path):
    """The visible pictures, next to the thermal ones. None if there are none."""
    for root in (data.parent, ROOT / "my_dataset", OLD / "my_dataset"):
        for name in ("visible", "visual", "visual_sorted"):
            folder = root / name
            if folder.is_dir() and any(p.suffix.lower() in EXTS for p in folder.rglob("*")):
                return folder
    return None


def find_emotion_net():
    """The network trained on emotion photos, wherever it was downloaded to. None if missing."""
    for folder in (ROOT, C.MODEL_DIR, ROOT.parent, ROOT.parent.parent):
        found = sorted(folder.glob("enet_b0_8*.onnx")) + [f for f in [folder / "emotion_net.onnx"] if f.exists()]
        if found:
            return found[0]
    return None


def emotion_net_lines() -> list:
    r = json.loads((C.OUTPUT_DIR / "emotion_net_scores.json").read_text(encoding="utf-8"))
    lines = ["", "## Emotion network", "", f"{r['clips']} clips of {r['people']} people, {len(r['emotions'])} emotions, tested on "
             f"people left out of training. Averages over {r['groupings']} ways of grouping the people. \"Person's average\" "
             "compares each clip with the average of that person's clips, so it needs several of them.", "",
             "| Version | Whole clips | 95% range | Macro F1 | Single frames |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['clips']:.1%} | {v['range_95'][0]:.0%} to {v['range_95'][1]:.0%} | {v['macro_f1']:.1%} "
              f"| {v['single_frames']:.1%} |" for k, v in r["scores"].items()]
    lines.append(f"| Always guessing the most common emotion | {r['always_guessing_the_most_common']:.1%} | | | |")
    b = r.get("broad_feelings")
    if b:
        lines += ["", f"Only {', '.join(b['feelings'])}, without surprise, visible + thermal:", "",
                  "| Version | Whole clips | 95% range | Balanced |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['clips']:.1%} | {v['range_95'][0]:.0%} to {v['range_95'][1]:.0%} | {v['balanced']:.1%} |" for k, v in b["scores"].items()]
        lines.append(f"| Always guessing the most common | {b['always_guessing_the_most_common']:.1%} | | {1 / len(b['feelings']):.1%} |")
    return lines


def fusion_lines() -> list:
    r = json.loads((C.OUTPUT_DIR / "fusion_scores.json").read_text(encoding="utf-8"))
    lines = ["", "## Visible + thermal fusion", "",
             f"{r['images']} matched pairs from {r['clips']} clips of {r['people']} people. "
             f"Emotions: {', '.join(r['emotions'])}. Five rounds, each tested on people left out of training.", "",
             "| Version | Accuracy | 95% range | Macro F1 | Whole clips right |", "|---|---|---|---|---|"]
    for name, s in r["scores"].items():
        low, high = s["range_95"]
        lines.append(f"| {name} | {s['accuracy']:.1%} | {low:.0%} to {high:.0%} | {s['macro_f1']:.1%} | {s['clip_accuracy']:.1%} |")
    lines += [f"| Always guessing the most common emotion | {r['always_guessing_the_most_common']:.1%} | | | |", "",
              "Guessing from the size of the image files alone gets "
              + " and ".join(f"{v:.1%} ({k})" for k, v in r["from_image_size_alone"].items())
              + f". With frames split at random, 'Fusion, no attention' would seem to reach {r['wrong_random_split']:.1%}, "
              "because it has already seen those people. Every face is brought to the same sharpness before scoring, "
              "so that the models cannot use the image size.", "",
              "The range shows how much the score could move with other people. Where two ranges overlap a lot, "
              "neither version is shown to be better."]
    return lines


def latex_results() -> None:
    """The same scores as commands for a LaTeX report."""
    r = json.loads((C.OUTPUT_DIR / "fusion_scores.json").read_text(encoding="utf-8"))
    rows = [f"{name.replace('&', 'and')} & {s['accuracy']:.1%} & {s['range_95'][0]:.0%}--{s['range_95'][1]:.0%} "
            f"& {s['macro_f1']:.1%} \\\\" for name, s in r["scores"].items()]
    rows.append(f"Most common emotion & {r['always_guessing_the_most_common']:.1%} & & \\\\")
    text = "\n".join(rows).replace("%", "\\%")
    facts = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in (
        ("numpairs", r["images"]), ("numclips", r["clips"]), ("numpeople", r["people"]),
        ("emotionlist", ", ".join(r["emotions"])), ("sizethermal", f"{r['from_image_size_alone']['thermal']:.1%}".replace("%", "\\%")),
        ("randomsplit", f"{r['wrong_random_split']:.1%}".replace("%", "\\%")), ("resultrows", "\n" + text)))
    (C.OUTPUT_DIR / "results.tex").write_text(facts, encoding="utf-8")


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
    if "fusion" not in failed and (C.OUTPUT_DIR / "fusion_scores.json").exists():
        lines += fusion_lines()
        latex_results()
    if "emotion network" not in failed and (C.OUTPUT_DIR / "emotion_net_scores.json").exists():
        lines += emotion_net_lines()
    few = [e for e in C.EMOTIONS if 0 < len(people[e]) < 5]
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
    parser.add_argument("--visible", type=Path, help="Folder with the visible pictures of the same moments")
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

    visible = args.visible or find_visible(data)
    if visible is None:
        print("\nNo visible pictures found, so fusion is skipped.")
        old = C.OUTPUT_DIR / "fusion_scores.json"
        if old.exists():
            failed.append("fusion")
    elif not run("models/fusion.py", "--visible", str(visible), "--thermal", str(data)):
        failed.append("fusion")

    weights = find_emotion_net()
    if weights is None:
        print("\nNo enet_b0_8 .onnx file found, so the emotion network is skipped. The README says where to get it.")
    elif visible is not None and not run("models/emotion_net.py", "--weights", str(weights), "--visible", str(visible), "--thermal", str(data)):
        failed.append("emotion network")

    out = write_results(samples, failed)
    print(f"\n{out.read_text(encoding='utf-8')}\nFinished in {(time.time() - start) / 60:.0f} minutes. Saved to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
