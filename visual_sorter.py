#!/usr/bin/env python3
import os
import shutil
from pathlib import Path

# Target emotion categories
EMOTIONS = ["surprise", "sadness", "neutral", "happy", "fear", "disgust", "anger"]

def sort_dataset_visuals(dataset_root: str):
    root_path = Path(dataset_root)
    
    src_path = root_path / "visual"
    out_base_path = root_path / "visual_sorted"
    
    if not src_path.exists():
        print(f"[!] Error: The source folder '{src_path.resolve()}' does not exist.")
        return
        
    sorted_counts = {emo: 0 for emo in EMOTIONS}
    skipped_count = 0
    
    print(f"[*] Scanning unfiltered images in: {src_path.resolve()}")
    print(f"[*] Sorting destination root set to: {out_base_path.resolve()}\n")
    
    for file_path in src_path.glob("*.jpg"):
        filename = file_path.name
        matched_emotion = None
        
        for emo in EMOTIONS:
            # Flexible mapping rules to ensure filenames match irrespective of dataset labeling conventions
            if emo == "sadness":
                # Check for either variations: '_sadness_' or '_sad_'
                tokens_to_check = ["sadness", "sad"]
            elif emo == "anger":
                # Check for either variations: '_anger_' or '_angry_'
                tokens_to_check = ["anger", "angry"]
            else:
                tokens_to_check = [emo]
                
            # If any of the possible lookup string variants exist in the filename, assign it
            if any(f"_{token}_" in filename.lower() for token in tokens_to_check):
                matched_emotion = emo
                break
        
        if matched_emotion:
            target_dir = out_base_path / matched_emotion
            target_dir.mkdir(parents=True, exist_ok=True)
            
            dest_path = target_dir / filename
            shutil.copy2(str(file_path), str(dest_path))
            
            sorted_counts[matched_emotion] += 1
        else:
            skipped_count += 1
            
    print("─" * 55)
    print("  Dataset Visual Mapping Operations Completed  ")
    print("─" * 55)
    for emo, count in sorted_counts.items():
        print(f"  📂 Mapped path: {out_base_path.name}/{emo:<10} ➔ {count} files copied")
    print(f"  🚫 Unmatched/Skipped Files: {skipped_count}")
    print("─" * 55 + "\n")

if __name__ == "__main__":
    # Absolute or relative target root path
    DATASET_ROOT_DIR = "./my_dataset"
    
    sort_dataset_visuals(dataset_root=DATASET_ROOT_DIR)