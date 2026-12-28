"""
core/feature_extraction.py
===========================
STAGE 4 — LBP + HOG Feature Extraction on Greyscale Thermal Maps

What this file does:
  • Converts each ROI to greyscale (if not already)
  • Applies CLAHE enhancement on each patch
  • Extracts LBP (Local Binary Pattern) histogram per ROI
    → Captures thermal micro-texture (skin blood-flow patterns)
  • Extracts HOG (Histogram of Oriented Gradients) per ROI
    → Captures facial muscle gradient patterns
  • Concatenates LBP + HOG across all 6 ROIs → single feature vector
  • Feature vector feeds SVM and Random Forest classifiers

Typical output dimensions (64×64 ROI, default params):
  LBP : 26 bins × 6 ROIs = 156 features
  HOG : ~324    × 6 ROIs = ~1944 features
  Total: ~1750 features per face

Run standalone:
  python core/feature_extraction.py --image face.jpg
  python core/feature_extraction.py --webcam
"""

import os
import sys
import cv2
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from skimage.feature import hog, local_binary_pattern
except ImportError:
    raise ImportError("Install scikit-image:  pip install scikit-image")

import config as C
from core.roi_extraction import ThermalPreprocessor


# ─────────────────────────────────────────────────────────────────────────────
#  LBP Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class LBPExtractor:
    """
    Local Binary Pattern feature extraction for thermal texture analysis.

    How LBP works:
    ──────────────
    For each pixel, compare it to its N neighbours arranged in a circle of
    radius R. Encode 1 if neighbour >= centre, else 0. Concatenate bits → binary
    number → LBP code. Compute histogram of LBP codes → feature vector.

    Why LBP on thermal ROIs:
    ─────────────────────────
    • Stress / arousal: capillary blood distribution → fine thermal texture
    • Fear: piloerection + vasoconstriction → distinct texture pattern in nasal ROI
    • LBP is rotation-invariant → robust to slight head tilts after alignment
    • Very fast (< 1 ms per ROI on CPU)
    • Not affected by uniform temperature shifts (only local differences matter)

    Params:
        radius   : circle radius (pixels). Larger = coarser texture.
        n_points : number of sample points. Must be 8*radius for best results.
        method   : "uniform" (recommended — removes high-frequency noise),
                   "default" (all 2^n patterns),
                   "nri_uniform" (fully rotation-invariant)
    """

    def __init__(
        self,
        radius:   int = C.LBP_RADIUS,
        n_points: int = C.LBP_POINTS,
        method:   str = "uniform",
    ):
        self.radius   = radius
        self.n_points = n_points
        self.method   = method
        # Histogram bins: n_points+2 for uniform; 2^n_points for default
        self.n_bins   = (n_points + 2) if method == "uniform" else (2 ** n_points)

    def extract(self, grey: np.ndarray) -> np.ndarray:
        """
        Compute normalised LBP histogram for one greyscale patch.

        Args:
            grey: 2D uint8 array (single ROI)

        Returns:
            float32 array of shape (n_bins,) — normalised to sum=1
        """
        # LBP requires float input
        lbp = local_binary_pattern(
            grey.astype(np.float64),
            P      = self.n_points,
            R      = self.radius,
            method = self.method,
        )
        hist, _ = np.histogram(
            lbp.ravel(),
            bins  = self.n_bins,
            range = (0, self.n_bins),
            density = True,   # normalise: sum = 1
        )
        return hist.astype(np.float32)

    def lbp_image(self, grey: np.ndarray) -> np.ndarray:
        """Return the raw LBP-encoded image (for visualisation)."""
        return local_binary_pattern(
            grey.astype(np.float64), self.n_points, self.radius, self.method
        )

    def extract_all_rois(
        self,
        rois: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Extract LBP histogram for each ROI separately."""
        return {name: self.extract(roi) for name, roi in rois.items()}

    @property
    def feature_dim(self) -> int:
        return self.n_bins


# ─────────────────────────────────────────────────────────────────────────────
#  HOG Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class HOGExtractor:
    """
    Histogram of Oriented Gradients feature extraction for facial geometry.

    How HOG works:
    ──────────────
    Divide image into cells (e.g. 8×8 pixels).
    For each cell: compute gradient magnitude + direction.
    Bin gradients into N orientation buckets (histogram).
    Normalise histograms over blocks of cells.
    Concatenate all block histograms → feature vector.

    Why HOG on thermal ROIs:
    ─────────────────────────
    • Facial muscle contractions create gradient edges visible in thermal
    • Eyebrow raise (surprise/stress) → horizontal gradient in periorbital
    • Lip compression (disgust/stress) → strong gradient at nasal-cheek border
    • HOG is scale-invariant within the normalised ROI patch
    • Captures geometric shape changes even without colour

    Params:
        orientations : gradient direction bins (9 standard)
        ppc          : pixels per cell (8×8 standard)
        cpb          : cells per block for normalisation (2×2 standard)
    """

    def __init__(
        self,
        orientations: int             = C.HOG_ORIENT,
        ppc:          Tuple[int, int] = C.HOG_PPC,
        cpb:          Tuple[int, int] = C.HOG_CPB,
    ):
        self.orientations = orientations
        self.ppc = ppc
        self.cpb = cpb

    def extract(self, grey: np.ndarray) -> np.ndarray:
        """
        Compute HOG feature vector for one greyscale patch.

        Args:
            grey: 2D uint8 array (single ROI, typically 64×64)

        Returns:
            float32 feature vector
        """
        feat = hog(
            grey,
            orientations   = self.orientations,
            pixels_per_cell = self.ppc,
            cells_per_block = self.cpb,
            block_norm      = "L2-Hys",    # robust normalisation
            feature_vector  = True,
        )
        return feat.astype(np.float32)

    def extract_with_visualisation(
        self,
        grey: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract HOG features and return visualisation image.

        Returns:
            (feature_vector, hog_image)
        """
        feat, vis_img = hog(
            grey,
            orientations    = self.orientations,
            pixels_per_cell = self.ppc,
            cells_per_block = self.cpb,
            block_norm      = "L2-Hys",
            feature_vector  = True,
            visualize       = True,
        )
        return feat.astype(np.float32), vis_img

    def extract_all_rois(
        self,
        rois: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Extract HOG features for each ROI separately."""
        return {name: self.extract(roi) for name, roi in rois.items()}

    def feature_dim_for(self, h: int, w: int) -> int:
        """Compute output dimension for a patch of given size."""
        n_cells_x = w // self.ppc[1]
        n_cells_y = h // self.ppc[0]
        n_blocks_x = n_cells_x - self.cpb[1] + 1
        n_blocks_y = n_cells_y - self.cpb[0] + 1
        return n_blocks_y * n_blocks_x * self.cpb[0] * self.cpb[1] * self.orientations


# ─────────────────────────────────────────────────────────────────────────────
#  Combined Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Full feature pipeline for one face:
      aligned face
        → extract 6 grey ROIs
        → CLAHE enhance each
        → LBP histogram per ROI
        → HOG feature vector per ROI
        → Concatenate LBP+HOG per ROI
        → Stack all 6 ROIs → final feature vector

    The final vector feeds the SVM and RF classifiers directly.
    The CNN receives the raw aligned face image (separate path).
    """

    def __init__(self):
        self.preprocessor = ThermalPreprocessor()
        self.lbp          = LBPExtractor()
        self.hog_ex       = HOGExtractor()

    def extract_one_roi(
        self,
        roi:     np.ndarray,
        enhance: bool = True,
    ) -> np.ndarray:
        """
        LBP + HOG feature vector for one ROI patch.

        Processing steps:
        1. Convert to greyscale (if colour)
        2. Normalise to [0, 255]
        3. CLAHE enhancement (boosts thermal contrast)
        4. LBP histogram (texture)
        5. HOG feature vector (geometry)
        6. Concatenate → return

        Args:
            roi:     one ROI patch (grey or BGR, any size)
            enhance: apply CLAHE before feature extraction

        Returns:
            float32 array: [lbp_features | hog_features]
        """
        # Step 1-2: greyscale + normalise
        grey = self.preprocessor.to_grey(roi)
        grey = self.preprocessor.normalise(grey)

        # Step 3: CLAHE
        if enhance:
            grey = self.preprocessor.clahe(grey)

        # Step 4: LBP
        lbp_feat = self.lbp.extract(grey)

        # Step 5: HOG
        hog_feat = self.hog_ex.extract(grey)

        # Step 6: Concatenate
        return np.concatenate([lbp_feat, hog_feat]).astype(np.float32)

    def extract_all_rois(
        self,
        rois:    Dict[str, np.ndarray],
        enhance: bool = True,
    ) -> np.ndarray:
        """
        Extract and concatenate features across all 6 ROIs.
        Order: config.ROI_ORDER

        Returns:
            Single flat float32 vector (length ~ 1750 for 64×64 ROIs)
        """
        vecs = [self.extract_one_roi(rois[name], enhance) for name in C.ROI_ORDER]
        return np.concatenate(vecs).astype(np.float32)

    def per_roi_features(
        self,
        rois: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Return feature vector separately for each ROI.
        Useful for ROI ablation studies.
        """
        return {name: self.extract_one_roi(roi) for name, roi in rois.items()}

    def split_lbp_hog(
        self,
        roi: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (lbp_features, hog_features) separately.
        Useful for ablation: LBP-only vs HOG-only vs combined.
        """
        grey = self.preprocessor.full_pipeline(roi)
        return self.lbp.extract(grey), self.hog_ex.extract(grey)

    def total_feature_dim(self) -> int:
        """Compute total feature vector length analytically."""
        dummy = np.zeros(C.ROI_SIZE, dtype=np.uint8)
        roi_dim = len(self.extract_one_roi(dummy, enhance=False))
        return len(C.ROI_ORDER) * roi_dim

    # ─────────────────────────────────────────────────────────────────────────
    #  Visualisations
    # ─────────────────────────────────────────────────────────────────────────

    def visualise_lbp(
        self,
        rois:      Dict[str, np.ndarray],
        save_path: Optional[str] = None,
        show:      bool = False,
    ):
        """
        2-row figure: top = LBP images, bottom = LBP histograms.
        """
        fig, axes = plt.subplots(2, len(C.ROI_ORDER), figsize=(20, 6))
        fig.patch.set_facecolor("#0a0a15")

        for i, name in enumerate(C.ROI_ORDER):
            roi  = rois[name]
            grey = self.preprocessor.full_pipeline(roi)

            lbp_img  = self.lbp.lbp_image(grey)
            lbp_hist = self.lbp.extract(grey)

            # Top row: LBP image
            axes[0, i].imshow(lbp_img, cmap="hot")
            col = "#{:02x}{:02x}{:02x}".format(*C.ROI_COLORS[name][::-1])
            axes[0, i].set_title(name.replace("_", "\n"), color=col,
                                 fontsize=8, fontweight="bold")
            axes[0, i].axis("off")

            # Bottom row: LBP histogram
            bar_cols = plt.cm.inferno(np.linspace(0.2, 0.9, len(lbp_hist)))
            axes[1, i].bar(range(len(lbp_hist)), lbp_hist, color=bar_cols)
            axes[1, i].set_facecolor("#111125")
            axes[1, i].set_xlabel("LBP bin", fontsize=7, color="white")
            axes[1, i].set_ylabel("Density", fontsize=7, color="white")
            axes[1, i].tick_params(colors="white", labelsize=6)

        for ax in axes.flat:
            ax.set_facecolor("#111125")

        fig.suptitle("LBP Thermal Texture Analysis per ROI",
                     color="white", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Features] LBP visualisation → {save_path}")
        if show:
            plt.show()

    def visualise_hog(
        self,
        rois:      Dict[str, np.ndarray],
        save_path: Optional[str] = None,
        show:      bool = False,
    ):
        """
        2-row figure: top = original ROI, bottom = HOG gradient image.
        """
        fig, axes = plt.subplots(2, len(C.ROI_ORDER), figsize=(20, 6))
        fig.patch.set_facecolor("#0a0a15")

        for i, name in enumerate(C.ROI_ORDER):
            roi  = rois[name]
            grey = self.preprocessor.full_pipeline(roi)
            _, hog_img = self.hog_ex.extract_with_visualisation(grey)

            col = "#{:02x}{:02x}{:02x}".format(*C.ROI_COLORS[name][::-1])

            axes[0, i].imshow(grey, cmap="inferno")
            axes[0, i].set_title(name.replace("_", "\n"), color=col,
                                 fontsize=8, fontweight="bold")
            axes[0, i].axis("off")

            axes[1, i].imshow(hog_img, cmap="hot")
            axes[1, i].set_xlabel("HOG gradients", fontsize=7, color="white")
            axes[1, i].axis("off")

        for ax in axes.flat:
            ax.set_facecolor("#111125")

        fig.suptitle("HOG Gradient Analysis per ROI",
                     color="white", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
        if show:
            plt.show()

    def visualise_feature_vector(
        self,
        rois:      Dict[str, np.ndarray],
        save_path: Optional[str] = None,
        show:      bool = False,
    ):
        """
        Plot full concatenated feature vector as a heatmap.
        Shows LBP section vs HOG section per ROI.
        """
        roi_feats = self.per_roi_features(rois)
        all_vecs  = [roi_feats[name] for name in C.ROI_ORDER]
        mat       = np.array(all_vecs)   # shape: (5, feature_dim_per_roi)

        fig, axes = plt.subplots(2, 1, figsize=(16, 5),
                                 gridspec_kw={"height_ratios": [4, 1]})
        fig.patch.set_facecolor("#0a0a15")

        im = axes[0].imshow(mat, aspect="auto", cmap="plasma",
                            interpolation="nearest")
        axes[0].set_yticks(range(len(C.ROI_ORDER)))
        axes[0].set_yticklabels(C.ROI_ORDER, color="white", fontsize=9)
        axes[0].set_xlabel("Feature index", color="white")
        axes[0].set_title("Feature Vector Heatmap (LBP + HOG per ROI)",
                          color="white", fontsize=12, fontweight="bold")
        axes[0].tick_params(colors="white")
        plt.colorbar(im, ax=axes[0], fraction=0.015)

        # Combined vector
        combined = np.concatenate(all_vecs)
        axes[1].plot(combined, color="#3498db", lw=0.6)
        axes[1].fill_between(range(len(combined)), combined, alpha=0.3, color="#3498db")
        axes[1].set_facecolor("#111125")
        axes[1].set_xlabel("Feature index", color="white")
        axes[1].set_ylabel("Value", color="white")
        axes[1].tick_params(colors="white")

        for ax in axes:
            ax.set_facecolor("#111125")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
        if show:
            plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone run
# ─────────────────────────────────────────────────────────────────────────────

def demo_image(image_path: str, yolo_weights: str):
    from core.face_detection  import IRFaceDetector
    from core.face_alignment  import FaceAligner
    from core.roi_extraction  import ROIExtractor

    frame = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise FileNotFoundError(image_path)
    if frame.dtype == np.uint16:
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    detector    = IRFaceDetector(yolo_weights)
    aligner     = FaceAligner()
    roi_ex      = ROIExtractor()
    feature_ex  = FeatureExtractor()

    detections = detector.detect(frame)
    if not detections:
        print("[Features] No faces detected."); return

    stem = Path(image_path).stem

    for i, det in enumerate(detections):
        crop    = detector.crop_face(frame, det["box"])
        aligned = aligner.align(crop)
        grey_rois = roi_ex.extract_enhanced(aligned)

        # Per-ROI features
        per_roi = feature_ex.per_roi_features(grey_rois)
        print(f"\n[Features] Face {i}:")
        for name, vec in per_roi.items():
            l_feat, h_feat = feature_ex.split_lbp_hog(grey_rois[name])
            print(f"  {name:<14} LBP={len(l_feat):3d}  HOG={len(h_feat):4d}  "
                  f"total={len(vec):4d}  "
                  f"mean={vec.mean():.4f}  std={vec.std():.4f}")

        # Full vector
        full_vec = feature_ex.extract_all_rois(grey_rois)
        print(f"  Full vector: {len(full_vec)} features")
        print(f"  Total dim expected: {feature_ex.total_feature_dim()}")

        # Save visualisations
        feature_ex.visualise_lbp(
            grey_rois,
            save_path=str(C.OUTPUT_DIR / f"{stem}_face{i}_lbp.png"),
        )
        feature_ex.visualise_hog(
            grey_rois,
            save_path=str(C.OUTPUT_DIR / f"{stem}_face{i}_hog.png"),
        )
        feature_ex.visualise_feature_vector(
            grey_rois,
            save_path=str(C.OUTPUT_DIR / f"{stem}_face{i}_feature_vector.png"),
        )
        print(f"  Visualisations saved to {C.OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 4 — LBP + HOG Feature Extraction",
        epilog="""
Examples:
  python core/feature_extraction.py --image face.jpg
  python core/feature_extraction.py --webcam
        """,
    )
    parser.add_argument("--image",   help="Path to image file")
    parser.add_argument("--webcam",  action="store_true")
    parser.add_argument("--weights", default=C.YOLO_WEIGHTS)
    args = parser.parse_args()

    if args.image:
        demo_image(args.image, args.weights)
    elif args.webcam:
        print("Feature extraction webcam demo — run pipeline.py --webcam instead")
    else:
        parser.print_help()
