import os
import sys
import cv2
import time
import argparse
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List, Optional

# ==============================================================================
# CONFIGURATION MODULE
# ==============================================================================
class Config:
    ROOT_DIR = Path(__file__).parent.resolve()
    OUTPUT_DIR = ROOT_DIR / "outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Model save paths
    MODEL_PATH = ROOT_DIR / "emotion_model.pkl"
    SCALER_PATH = ROOT_DIR / "emotion_scaler.pkl"

    # YOLOv8 Settings
    YOLO_WEIGHTS = "yolov8n.pt"  # Auto-downloads from Ultralytics
    YOLO_IMGSZ = 640
    YOLO_CONF = 0.25
    YOLO_IOU = 0.45

    # Face Alignment & ROI Settings
    ALIGNED_SIZE = 256
    ROI_SIZE = (64, 64)
    ROI_ORDER = ["forehead", "nasal_tip", "left_cheek", "right_cheek", "periorbital"]

    # Fractional bounding coordinates: (x, y, width, height) mapped on 256x256 space
    ROI_DEFS = {
        "forehead":    (0.25, 0.10, 0.50, 0.18),
        "nasal_tip":   (0.40, 0.50, 0.20, 0.15),
        "left_cheek":  (0.15, 0.55, 0.22, 0.20),
        "right_cheek": (0.63, 0.55, 0.22, 0.20),
        "periorbital": (0.20, 0.32, 0.60, 0.15)
    }

    # Visualizer BGR mapping
    ROI_COLORS = {
        "forehead":    (0, 255, 255),    # Yellow
        "nasal_tip":   (255, 0, 0),      # Blue
        "left_cheek":  (0, 255, 0),      # Green
        "right_cheek": (0, 165, 255),    # Orange
        "periorbital": (0, 0, 255)       # Red
    }

    # Texture & Geometry Settings (Stage 4)
    LBP_RADIUS = 3
    LBP_POINTS = 24
    HOG_ORIENT = 9
    HOG_PPC = (8, 8)
    HOG_CPB = (2, 2)


# ==============================================================================
# STAGE 1: FACE DETECTION
# ==============================================================================
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Missing dependency. Please run: pip install ultralytics")

class IRFaceDetector:
    def __init__(self, weights: str = Config.YOLO_WEIGHTS):
        self.model = YOLO(weights)

    def detect(self, frame: np.ndarray) -> List[Dict]:
        if frame.dtype == np.uint16:
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        if frame.ndim == 2:
            img_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            img_bgr = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = frame

        results = self.model.predict(
            img_bgr, imgsz=Config.YOLO_IMGSZ, conf=Config.YOLO_CONF,
            iou=Config.YOLO_IOU, verbose=False, agnostic_nms=True
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            detections.append({
                "box": (x1, y1, x2, y2),
                "conf": float(box.conf[0]),
                "cls": int(box.cls[0]),
                "area": (x2 - x1) * (y2 - y1)
            })
        detections.sort(key=lambda d: -d["area"])
        return detections

    def crop_face(self, frame: np.ndarray, box: Tuple[int, int, int, int], pad: float = 0.18) -> np.ndarray:
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
        return frame[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)].copy()


# ==============================================================================
# STAGE 2: FACE ALIGNMENT
# ==============================================================================
try:
    import mediapipe as mp
except ImportError:
    raise ImportError("Missing dependency. Please run: pip install mediapipe")

class FaceAligner:
    LEFT_EYE_X = 0.35
    RIGHT_EYE_X = 0.65
    EYE_Y = 0.40

    def __init__(self, target_size: int = Config.ALIGNED_SIZE):
        self.target = target_size
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.25, min_tracking_confidence=0.25
        )

    def _extract_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        if image.dtype != np.uint8:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        return np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)

    def align_with_info(self, face_crop: np.ndarray) -> Tuple[np.ndarray, Dict]:
        landmarks = self._extract_landmarks(face_crop)
        info = {"landmarks_found": False, "angle": 0.0, "scale": 1.0}
        
        if landmarks is None:
            return cv2.resize(face_crop, (self.target, self.target)), info

        le = landmarks[[33, 160, 158, 133, 153, 144]].mean(axis=0)
        re = landmarks[[362, 385, 387, 263, 373, 380]].mean(axis=0)
        
        dy, dx = float(re[1] - le[1]), float(re[0] - le[0])
        angle = np.degrees(np.arctan2(dy, dx))
        scale = ((self.RIGHT_EYE_X - self.LEFT_EYE_X) * self.target) / (float(np.linalg.norm(re - le)) + 1e-6)
        eye_centre = (le + re) / 2.0

        M = cv2.getRotationMatrix2D((float(eye_centre[0]), float(eye_centre[1])), angle, scale)
        M[0, 2] += self.target * 0.50 - eye_centre[0]
        M[1, 2] += self.target * self.EYE_Y - eye_centre[1]

        aligned = cv2.warpAffine(face_crop, M, (self.target, self.target), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        info.update({"landmarks_found": True, "angle": angle, "scale": scale})
        return aligned, info


# ==============================================================================
# STAGE 3: ROI EXTRACTION & DIFFERENTIAL THERMOGRAPHY
# ==============================================================================
class ROIExtractor:
    @staticmethod
    def to_grey(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2: return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def extract_grey(self, aligned_face: np.ndarray) -> Dict[str, np.ndarray]:
        h, w = aligned_face.shape[:2]
        rois = {}
        for name in Config.ROI_ORDER:
            nx, ny, nw, nh = Config.ROI_DEFS[name]
            patch = aligned_face[max(0, int(ny*h)):min(h, int((ny+nh)*h)), max(0, int(nx*w)):min(w, int((nx+nw)*w))]
            if patch.size == 0:
                rois[name] = np.zeros(Config.ROI_SIZE, dtype=np.uint8)
            else:
                rois[name] = cv2.resize(self.to_grey(patch), Config.ROI_SIZE, interpolation=cv2.INTER_LANCZOS4)
        return rois

    def extract_enhanced(self, aligned_face: np.ndarray) -> Dict[str, np.ndarray]:
        grey_rois = self.extract_grey(aligned_face)
        enhanced = {}
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        for name, roi in grey_rois.items():
            denoised = cv2.GaussianBlur(roi, (3, 3), 0)
            enhanced[name] = clahe.apply(denoised)
        return enhanced

    def thermal_stats(self, rois: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        stats = {}
        for name, roi in rois.items():
            g = roi.astype(np.float32)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            grad = float(np.sqrt(gx**2 + gy**2).mean())
            mean, std = float(g.mean()), float(g.std()) + 1e-8
            stats[name] = {
                "mean": mean, "std": std, "max": float(g.max()), "min": float(g.min()),
                "range": float(g.max() - g.min()), "gradient": grad,
                "skewness": float(((g - mean) ** 3).mean() / (std ** 3))
            }
        return stats

    def differential_analysis(self, stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        means = {k: v["mean"] for k, v in stats.items()}
        g_mean = float(np.mean(list(means.values())))
        lc, rc = means.get("left_cheek", g_mean), means.get("right_cheek", g_mean)
        return {
            "nasal_drop":    means.get("forehead", 0) - means.get("nasal_tip", 0),
            "orbital_cool":  g_mean - means.get("periorbital", g_mean),
            "forehead_rise": means.get("forehead", 0) - g_mean,
            "cheek_asym":    abs(lc - rc),
            "cheek_heat":    ((lc + rc) / 2.0) - g_mean,
            "global_mean":   g_mean
        }

    def draw_roi_boxes(self, aligned_face: np.ndarray, stats: Optional[Dict] = None) -> np.ndarray:
        vis = cv2.cvtColor(aligned_face, cv2.COLOR_GRAY2BGR) if aligned_face.ndim == 2 else aligned_face.copy()
        h, w = vis.shape[:2]
        for name in Config.ROI_ORDER:
            nx, ny, nw, nh = Config.ROI_DEFS[name]
            color = Config.ROI_COLORS[name]
            x1, y1 = int(nx * w), int(ny * h)
            x2, y2 = int((nx + nw) * w), int((ny + nh) * h)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{name[:4]} m={stats[name]['mean']:.0f}" if (stats and name in stats) else name.replace("_", " ")
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            cv2.rectangle(vis, (x1, max(y1 - lh - 6, 0)), (x1 + lw + 4, max(y1, lh + 6)), color, -1)
            cv2.putText(vis, label, (x1 + 2, max(y1 - 2, lh + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 0, 0), 1, cv2.LINE_AA)
        return vis


# ==============================================================================
# STAGE 4: FEATURE EXTRACTION
# ==============================================================================
try:
    from skimage.feature import hog, local_binary_pattern
except ImportError:
    raise ImportError("Missing dependency. Please run: pip install scikit-image")

class FeatureExtractor:
    def extract_all_rois(self, rois: Dict[str, np.ndarray]) -> np.ndarray:
        vecs = []
        for name in Config.ROI_ORDER:
            grey = rois[name]
            lbp = local_binary_pattern(grey, P=Config.LBP_POINTS, R=Config.LBP_RADIUS, method="uniform")
            n_bins = Config.LBP_POINTS + 2
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
            
            hog_feat = hog(grey, orientations=Config.HOG_ORIENT, pixels_per_cell=Config.HOG_PPC,
                           cells_per_block=Config.HOG_CPB, block_norm="L2-Hys", feature_vector=True)
            
            vecs.append(np.concatenate([lbp_hist, hog_feat]))
        return np.concatenate(vecs).astype(np.float32)


# ==============================================================================
# STAGE 5: EMOTION RECOGNITION (MODEL LOADING & PREDICTION)
# ==============================================================================
try:
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise ImportError("Missing dependency. Please run: pip install scikit-learn")

class EmotionClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.load_model()

    def load_model(self):
        if Config.MODEL_PATH.exists() and Config.SCALER_PATH.exists():
            try:
                with open(Config.MODEL_PATH, "rb") as f:
                    self.model = pickle.load(f)
                with open(Config.SCALER_PATH, "rb") as f:
                    self.scaler = pickle.load(f)
                print("[EmotionClassifier] Custom model and scaler loaded successfully.")
            except Exception as e:
                print(f"[Warning] Failed to load model files: {e}. Falling back to Rule-Based Mode.")
        else:
            print("[System Info] Custom model files not found. Using physiological rule-based classification.")

    def predict(self, feature_vector: np.ndarray, differentials: Dict[str, float]) -> Tuple[str, float]:
        """
        Inference engine: Uses a trained SVM model if available, 
        otherwise drops back to physiological heuristics based on facial thermal differentials.
        """
        if self.model is not None and self.scaler is not None:
            try:
                scaled_feat = self.scaler.transform(feature_vector.reshape(1, -1))
                prediction = self.model.predict(scaled_feat)[0]
                # If classifier supports probabilities
                probs = self.model.predict_proba(scaled_feat)[0] if hasattr(self.model, "predict_proba") else [1.0]
                confidence = float(np.max(probs))
                return str(prediction).upper(), confidence
            except Exception as e:
                print(f"[Error] ML Inference error: {e}. Reverting to baseline rules.")

        # Heuristic/Rule-based Fallback (Forehead vs Nasal Tip vs Orbital Temperature)
        nasal_drop = differentials.get("nasal_drop", 0.0)
        orbital_cool = differentials.get("orbital_cool", 0.0)
        
        if nasal_drop > 8.0 and orbital_cool > 5.0:
            return "STRESSED / ANXIOUS", 0.85
        elif orbital_cool > 7.0:
            return "FATIGUED / EXHAUSTED", 0.80
        elif nasal_drop > 5.0:
            return "EXCITED / ACTIVE", 0.70
        else:
            return "NEUTRAL", 0.95


# ==============================================================================
# PIPELINE INTEGRATION RUNNERS
# ==============================================================================
def run_static_image(image_path: str):
    print(f"\n[Pipeline] Starting Static Image Runner: {image_path}")
    detector = IRFaceDetector()
    aligner = FaceAligner()
    roi_extractor = ROIExtractor()
    feat_extractor = FeatureExtractor()
    classifier = EmotionClassifier()

    frame = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        print(f"[Error] Failed to read {image_path}")
        return

    # Step 1: Detect
    detections = detector.detect(frame)
    if not detections:
        print("[Error] No face detected.")
        return
    face_crop = detector.crop_face(frame, detections[0]["box"])

    # Step 2: Align
    aligned_face, align_info = aligner.align_with_info(face_crop)
    
    # Step 3: ROIs
    grey_rois = roi_extractor.extract_grey(aligned_face)
    enhanced_rois = roi_extractor.extract_enhanced(aligned_face)
    stats = roi_extractor.thermal_stats(grey_rois)
    diff = roi_extractor.differential_analysis(stats)

    # Step 4: Feature Vector
    features = feat_extractor.extract_all_rois(enhanced_rois)

    # Step 5: Emotion Prediction
    emotion, confidence = classifier.predict(features, diff)

    print("\n" + "="*40 + "\n PIPELINE DIAGNOSTIC REPORT\n" + "="*40)
    print(f"  PREDICTED EMOTION  : {emotion} ({confidence*100:.1f}%)")
    print(f"  Nasal Temp Drop    : {diff['nasal_drop']:+.2f}")
    print(f"  Orbital Cooling    : {diff['orbital_cool']:+.2f}")
    print(f"  Feature Dimensions : {features.shape[0]}")
    
    # Draw metrics and output visualization image
    marked = roi_extractor.draw_roi_boxes(aligned_face, stats=stats)
    cv2.putText(marked, f"EMOTION: {emotion} ({confidence:.2f})", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    
    out_path = Config.OUTPUT_DIR / f"{Path(image_path).stem}_analyzed.png"
    cv2.imwrite(str(out_path), marked)
    print(f"[Success] Output visual analysis generated at: {out_path}\n")


def run_live_webcam(camera_index: int = 0):
    print(f"\n[Pipeline] Initializing live processing on webcam {camera_index}...")
    detector = IRFaceDetector()
    aligner = FaceAligner()
    roi_extractor = ROIExtractor()
    feat_extractor = FeatureExtractor()
    classifier = EmotionClassifier()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Error] Camera index {camera_index} could not be opened.")
        return

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret: break

        fps = 1.0 / max((time.time() - prev_time), 1e-6)
        prev_time = time.time()
        display_frame = frame.copy()

        # Step 1: Detect
        detections = detector.detect(frame)
        if detections:
            box = detections[0]["box"]
            cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            
            face_crop = detector.crop_face(frame, box)
            
            # Step 2: Align
            aligned, align_info = aligner.align_with_info(face_crop)

            if align_info["landmarks_found"]:
                # Step 3: ROI extraction & mapping
                grey_rois = roi_extractor.extract_grey(aligned)
                enhanced = roi_extractor.extract_enhanced(aligned)
                stats = roi_extractor.thermal_stats(grey_rois)
                diff = roi_extractor.differential_analysis(stats)

                # Step 4: Extract structural features
                features = feat_extractor.extract_all_rois(enhanced)

                # Step 5: Perform dynamic emotion recognition
                emotion, confidence = classifier.predict(features, diff)

                # Render analytical visual feedback dashboard
                mini_aligned = cv2.resize(aligned, (140, 140))
                mini_overlay = roi_extractor.draw_roi_boxes(mini_aligned, stats=None)
                h, w = display_frame.shape[:2]
                display_frame[10:150, w-150:w-10] = mini_overlay

                # UI Display values
                y = 40
                cv2.putText(display_frame, "EMOTION DIAGNOSTIC", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                y += 25
                cv2.putText(display_frame, f"CLASS: {emotion}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                y += 20
                cv2.putText(display_frame, f"CONF : {confidence*100:.1f}%", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                
                y += 25
                cv2.putText(display_frame, "THERMO-BIOMETRIC INDEX", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
                for k, v in diff.items():
                    y += 18
                    cv2.putText(display_frame, f"{k}: {v:+.1f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        else:
            cv2.putText(display_frame, "SCANNING... OBJECT MISSING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(display_frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("Fused Thermal Facial Pipeline", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==============================================================================
# PIPELINE TRAINING ENGINE
# ==============================================================================
def train_emotion_model(dataset_path: str):
    """
    Trains an SVM classifier from structured directories of facial images.
    Structure:
        dataset_path/
            Angry/
                img1.png...
            Neutral/
                img1.png...
    """
    print("\n" + "="*50 + "\n INITIALIZING MODEL TRAINING ENGINE \n" + "="*50)
    data_dir = Path(dataset_path)
    if not data_dir.exists():
        print(f"[Error] Dataset directory path does not exist: {dataset_path}")
        return

    detector = IRFaceDetector()
    aligner = FaceAligner()
    roi_extractor = ROIExtractor()
    feat_extractor = FeatureExtractor()

    features_list = []
    labels_list = []

    # Walk through folders matching class labels
    subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
    if not subdirs:
         print(f"[Error] Found 0 emotion label subdirectories in {dataset_path}")
         return

    print(f"Scanning labels: {[d.name for d in subdirs]}")

    for subdir in subdirs:
        label = subdir.name
        image_paths = list(subdir.glob("*"))
        print(f"Processing '{label}' folder ({len(image_paths)} image instances)...")

        for img_p in image_paths:
            frame = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
            if frame is None: continue

            # Stage 1-4 pipeline runs on training instances
            detections = detector.detect(frame)
            if not detections: continue
            
            face_crop = detector.crop_face(frame, detections[0]["box"])
            aligned, align_info = aligner.align_with_info(face_crop)
            if not align_info["landmarks_found"]: continue

            enhanced = roi_extractor.extract_enhanced(aligned)
            feat_vector = feat_extractor.extract_all_rois(enhanced)

            features_list.append(feat_vector)
            labels_list.append(label)

    if len(features_list) == 0:
        print("[Error] No feature representations extracted. Training canceled.")
        return

    X = np.array(features_list)
    y = np.array(labels_list)

    print(f"\n[Training] Total structural matrices extracted: {X.shape}")
    print("[Training] Standardizing feature distributions...")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("[Training] Fitting linear support vector machine...")
    # Linear model keeps features robust while training on small sample sizes
    model = SVC(kernel="linear", probability=True, C=1.0, random_state=42)
    model.fit(X_scaled, y)

    # Serialize artifacts
    with open(Config.MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(Config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print(f"[Success] Model saved at: {Config.MODEL_PATH}")
    print(f"[Success] Scaler saved at: {Config.SCALER_PATH}")
    print("="*50 + "\n TRAINING PROCESS COMPLETED!\n" + "="*50)


# ==============================================================================
# ENTRY CLI INTERFACE
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrated 5-Stage Thermal IR Face and Emotion Analysis Pipeline")
    parser.add_argument("--image", type=str, help="Run 5-stage analysis on a single static image")
    parser.add_argument("--webcam", type=int, help="Run real-time facial emotion recognition tracking (Webcam Index)")
    parser.add_argument("--train", type=str, help="Path to custom training dataset to train ML model")
    
    args = parser.parse_args()

    if args.train:
        train_emotion_model(args.train)
    elif args.image:
        run_static_image(args.image)
    elif args.webcam is not None:
        run_live_webcam(args.webcam)
    else:
        # Fallback default: run camera tracker if no parameters are specified
        print("[System Info] No action assigned. Launching camera index 0...")
        run_live_webcam(0)