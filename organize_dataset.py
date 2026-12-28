import os
import shutil
from collections import defaultdict

# --------------------------------------------------
# Dataset Location
# --------------------------------------------------

SOURCE_FOLDER = "my_dataset/thermal"

# New organized dataset
DESTINATION_FOLDER = "my_dataset/thermal_sorted"

# --------------------------------------------------
# Emotion Labels
# --------------------------------------------------

EMOTIONS = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
    "stress",
    "arousal",
]

# --------------------------------------------------
# Create destination folders
# --------------------------------------------------

os.makedirs(DESTINATION_FOLDER, exist_ok=True)

for emotion in EMOTIONS:
    os.makedirs(os.path.join(DESTINATION_FOLDER, emotion), exist_ok=True)

count = defaultdict(int)

# --------------------------------------------------
# Organize images
# --------------------------------------------------

for filename in os.listdir(SOURCE_FOLDER):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        continue

    lower = filename.lower()

    found = False

    for emotion in EMOTIONS:

        if emotion in lower:

            src = os.path.join(SOURCE_FOLDER, filename)
            dst = os.path.join(
                DESTINATION_FOLDER,
                emotion,
                filename
            )

            # Copy image
            shutil.copy2(src, dst)

            # If you want to MOVE instead of COPY
            # use:
            # shutil.move(src, dst)

            count[emotion] += 1
            found = True
            break

    if not found:
        print(f"Skipped : {filename}")

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n==============================")
print("Dataset Organization Complete")
print("==============================")

total = 0

for emotion in EMOTIONS:
    n = count[emotion]
    total += n
    print(f"{emotion:10s}: {n}")

print("------------------------------")
print("Total images:", total)