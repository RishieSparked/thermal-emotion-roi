"""
config.py
=========
Central configuration for the IR Human Monitoring System.
All constants, paths, and hyperparameters live here.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# ── Directory layout ─────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent
OUTPUT_DIR  = ROOT / "outputs"
MODEL_DIR   = ROOT / "saved_models"
LOG_DIR     = ROOT / "logs"

for _d in [OUTPUT_DIR, MODEL_DIR, LOG_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Emotion labels (Explicitly matching the active folders with images) ──────
EMOTIONS: List[str] = [
    "neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"
]
N_EMOTIONS   = len(EMOTIONS)
EMOTION_IDX  = {e: i for i, e in enumerate(EMOTIONS)}

# ── Fatigue dimension weights (Adjusted targets to map smoothly) ─────────────
COGNITIVE_WEIGHTS: Dict[str, float] = {
    "fear": 0.60, "angry": 0.40
}
PHYSICAL_WEIGHTS: Dict[str, float] = {
    "sad": 0.45, "disgust": 0.35, "angry": 0.20
}
ALERTNESS_WEIGHTS: Dict[str, float] = {
    "happy": 0.50, "surprise": 0.30, "neutral": 0.20
}

# ── ROI definitions (normalised x,y,w,h for 256×256 aligned face) ─────────────
ROI_COORDS: Dict[str, Tuple[float, float, float, float]] = {
    "forehead":    (0.26, 0.03, 0.48, 0.21),
    "nasal_tip":   (0.36, 0.50, 0.28, 0.17),
    "left_cheek":  (0.03, 0.43, 0.31, 0.30),
    "right_cheek": (0.66, 0.43, 0.31, 0.30),
    "periorbital": (0.17, 0.27, 0.66, 0.19),
    "perioral":    (0.27, 0.68, 0.46, 0.21),
}
ROI_ORDER = ["forehead", "nasal_tip", "left_cheek", "right_cheek", "periorbital", "perioral"]

# CRITICAL FIX ALIAS: Keeps roi_extraction.py from throwing an AttributeError
ROI_DEFS = ROI_COORDS

# BGR colours for visualisation
ROI_COLORS: Dict[str, Tuple[int, int, int]] = {
    "forehead":    (0,   200, 255),
    "nasal_tip":   (255, 128,   0),
    "left_cheek":  (50,  220, 100),
    "right_cheek": (150,  50, 255),
    "periorbital": (255,  50, 150),
    "perioral":    (0,   120, 220),
}

# ── YOLOv8 settings ───────────────────────────────────────────────────────────
# yolov8n.pt finds whole people. Put face weights next to this file to find faces.
YOLO_FACE            = ROOT / "yolov8n-face.pt"
YOLO_WEIGHTS         = str(YOLO_FACE) if YOLO_FACE.exists() else "yolov8n.pt"
YOLO_IMGSZ           = 640
YOLO_CONF            = 0.35
YOLO_IOU             = 0.45
YOLO_FINETUNE_EPOCHS = 60

# ── Alignment ─────────────────────────────────────────────────────────────────
ALIGNED_SIZE = 256          # output face size (pixels)
DETAIL_SIZE  = 80           # every face is first shrunk to this, so image size gives nothing away

# ── ROI output ────────────────────────────────────────────────────────────────
ROI_SIZE = (64, 64)

# ── LBP ──────────────────────────────────────────────────────────────────────
LBP_RADIUS  = 3
LBP_POINTS  = 24

# ── HOG ──────────────────────────────────────────────────────────────────────
HOG_ORIENT  = 9
HOG_PPC     = (8, 8)
HOG_CPB     = (2, 2)

# ── CNN ───────────────────────────────────────────────────────────────────────
CNN_IN_CH    = 1        # 1 = greyscale IR
CNN_INPUT    = 224
CNN_EPOCHS   = 40
CNN_LR       = 1e-4
CNN_BATCH    = 32
CNN_DROPOUT  = 0.40

# ── SVM / RF ─────────────────────────────────────────────────────────────────
SVM_C        = 10.0
RF_TREES     = 300

# ── Visible + thermal fusion ──────────────────────────────────────────────────
FUSION_PCA        = 16       # numbers kept per region and camera
FUSION_HIDDEN     = 32
FUSION_DROPOUT    = 0.30
FUSION_EPOCHS     = 120
FUSION_LR         = 3e-3
FUSION_SEEDS      = 3        # networks averaged into one prediction
MIN_PEOPLE        = 5        # emotions with fewer people cannot be tested fairly

# ── Drowsiness from landmarks (visible camera) ────────────────────────────────
EAR_CLOSED        = 0.20     # eye opening below this counts as closed
MAR_YAWN          = 0.60     # mouth opening above this counts as a yawn
NOD_DEGREES       = 15.0
DROWSY_WEIGHTS    = {"eyes": 0.5, "thermal": 0.2, "head": 0.3}   # set by hand, not validated

# ── Fatigue scoring ───────────────────────────────────────────────────────────
FATIGUE_WINDOW      = 30
COG_THRESHOLD       = 0.55
PHY_THRESHOLD       = 0.50