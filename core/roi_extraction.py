"""
core/roi_extraction.py
======================
STAGE 3 — ROI Extraction + Thermal Analysis

What this file does:
  • Crops 6 anatomical face regions from an aligned 256×256 face
  • Each ROI targets a specific physiological signal:

    ┌──────────────┬─────────────────────────────────────────────────────┐
    │ ROI          │ Physiological signal (from thermoregulation research)│
    ├──────────────┼─────────────────────────────────────────────────────┤
    │ Forehead     │ Sympathetic activation → blood flow ↑ → temp ↑     │
    │ Nasal tip    │ Vasoconstriction under stress → temp ↓              │
    │ Left cheek   │ Emotional flushing (happy / anger)                  │
    │ Right cheek  │ Emotional flushing (happy / anger)                  │
    │ Periorbital  │ Fatigue drooping → cooling; Fear → widening         │
    │ Perioral     │ Mouth and chin: smiling, yawning, mouth breathing   │
    └──────────────┴─────────────────────────────────────────────────────┘

  • Computes per-ROI temperature statistics (mean, std, max, gradient)
  • Computes ΔT differentials between ROIs (nasal cooling, orbital drop)
  • Produces thermal visualisations with inferno colourmap

Run standalone:
  python core/roi_extraction.py --image aligned_face.jpg
  python core/roi_extraction.py --webcam
"""

import os
import sys
import cv2
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as C


# ─────────────────────────────────────────────────────────────────────────────
#  Thermal Image Preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class ThermalPreprocessor:
    """
    Converts any IR image format to 8-bit greyscale and enhances contrast.

    Supported input formats:
      • 8-bit greyscale  (standard camera output)
      • 16-bit raw       (FLIR / LWIR raw radiometric)
      • BGR pseudo-colour (false-colour thermal visualisation)
      • Float32 normalised thermal array
    """

    @staticmethod
    def to_grey(img: np.ndarray) -> np.ndarray:
        """Convert any image to 8-bit greyscale."""
        # Float → uint8
        if img.dtype in (np.float32, np.float64):
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 16-bit raw thermal → 8-bit
        if img.dtype == np.uint16:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Already grey
        if img.ndim == 2:
            return img
        if img.ndim == 3 and img.shape[2] == 1:
            return img[:, :, 0]

        # BGR or BGRA → grey
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def normalise(grey: np.ndarray) -> np.ndarray:
        """Stretch pixel range to [0, 255]."""
        return cv2.normalize(grey, None, 0, 255, cv2.NORM_MINMAX)

    @staticmethod
    def clahe(grey: np.ndarray, clip: float = 2.5, grid: int = 8) -> np.ndarray:
        """
        CLAHE — Contrast Limited Adaptive Histogram Equalisation.
        Critical for IR: emotion-relevant regions differ by <5% intensity.
        CLAHE amplifies these subtle differences to make them discriminable.
        """
        enhancer = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        return enhancer.apply(grey)

    @staticmethod
    def denoise(grey: np.ndarray, method: str = "gaussian") -> np.ndarray:
        """
        Thermal noise reduction.
        • gaussian  — fast, mild blur
        • bilateral — edge-preserving (best for ROI boundaries)
        """
        if method == "gaussian":
            return cv2.GaussianBlur(grey, (3, 3), 0)
        elif method == "bilateral":
            return cv2.bilateralFilter(grey, 9, 75, 75)
        return grey

    @classmethod
    def full_pipeline(
        cls,
        img:     np.ndarray,
        denoise: bool = True,
        clahe:   bool = True,
    ) -> np.ndarray:
        """
        Complete preprocessing: any format → grey → normalise → denoise → CLAHE
        """
        grey = cls.to_grey(img)
        grey = cls.normalise(grey)
        if denoise:
            grey = cls.denoise(grey)
        if clahe:
            grey = cls.clahe(grey)
        return grey

    @staticmethod
    def pseudocolour(grey: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
        """Apply thermal false-colour LUT for visualisation."""
        if grey.dtype != np.uint8:
            grey = cv2.normalize(grey, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(grey, colormap)


# ─────────────────────────────────────────────────────────────────────────────
#  ROI Extractor
# ─────────────────────────────────────────────────────────────────────────────

class ROIExtractor:
    """
    Crops 6 anatomical regions from a geometrically aligned face image.

    Design notes:
    ─────────────
    • All coordinates are defined as fractions of the aligned face size,
      so they work on any face resolution (64px to 4K).
    • ROI sizes are chosen to match approximate physiological regions:
      Forehead = glabella + frontal zone (approx top 21% of face height)
      Nasal    = tip of nose + immediate surround (vasoconstriction zone)
      Cheeks   = zygomaticus major region (flushing indicator)
      Periorbital = orbicularis oculi + under-eye (fatigue indicator)
    • extract_grey() always returns single-channel for feature extraction
    • thermal_stats() returns per-ROI statistics treating pixel intensity
      as proportional to surface temperature (valid for calibrated LWIR)
    """

    def __init__(
        self,
        face_size:   int             = C.ALIGNED_SIZE,
        output_size: Tuple[int, int] = C.ROI_SIZE,
    ):
        self.face_size   = face_size
        self.output_size = output_size
        self.preprocessor = ThermalPreprocessor()

    # ─────────────────────────────────────────────────────────────────────────
    #  Core extraction
    # ─────────────────────────────────────────────────────────────────────────

    def extract(self, aligned_face: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all 6 ROI patches from an aligned face.

        Args:
            aligned_face: 256×256 aligned face (grey or BGR)

        Returns:
            Dict {roi_name: roi_image (output_size × output_size)}
            Same channel count as input.
        """
        h, w = aligned_face.shape[:2]
        rois = {}

        for name in C.ROI_ORDER:
            nx, ny, nw, nh = C.ROI_DEFS[name]

            # Convert normalised coords to pixels
            x1 = int(nx * w)
            y1 = int(ny * h)
            x2 = int((nx + nw) * w)
            y2 = int((ny + nh) * h)

            # Clamp to image bounds
            x1 = max(0, x1);  y1 = max(0, y1)
            x2 = min(w, x2);  y2 = min(h, y2)

            patch = aligned_face[y1:y2, x1:x2]

            if patch.size == 0:
                # Empty patch — return black placeholder
                if aligned_face.ndim == 2:
                    rois[name] = np.zeros(self.output_size, dtype=np.uint8)
                else:
                    rois[name] = np.zeros((*self.output_size, aligned_face.shape[2]),
                                          dtype=np.uint8)
            else:
                rois[name] = cv2.resize(patch, self.output_size,
                                        interpolation=cv2.INTER_LANCZOS4)

        return rois

    def extract_grey(self, aligned_face: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract ROIs and convert all to greyscale.
        Used for LBP + HOG feature extraction (Stage 4).
        """
        rois = self.extract(aligned_face)
        grey_rois = {}
        for name, roi in rois.items():
            if roi.ndim == 3:
                grey_rois[name] = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                grey_rois[name] = roi
        return grey_rois

    def extract_enhanced(
        self,
        aligned_face: np.ndarray,
        clahe:        bool = True,
        denoise:      bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Extract ROIs with full thermal preprocessing applied to each patch.
        Produces better LBP/HOG features for classification.
        """
        grey_rois = self.extract_grey(aligned_face)
        enhanced  = {}
        for name, roi in grey_rois.items():
            proc = self.preprocessor.normalise(roi)
            if denoise:
                proc = self.preprocessor.denoise(proc)
            if clahe:
                proc = self.preprocessor.clahe(proc)
            enhanced[name] = proc
        return enhanced

    # ─────────────────────────────────────────────────────────────────────────
    #  Thermal statistics (IR physiological analysis)
    # ─────────────────────────────────────────────────────────────────────────

    def thermal_stats(
        self,
        rois: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute pixel intensity statistics per ROI.

        In calibrated LWIR thermal images: pixel intensity ∝ surface temperature.
        These statistics are direct physiological measurements.

        Returns per-ROI dict:
            mean     — average surface temperature proxy
            std      — thermal variability (heterogeneity)
            max      — hottest pixel (stress peak)
            min      — coolest pixel
            range    — thermal spread within ROI
            gradient — mean Sobel gradient (thermal edge sharpness,
                       correlates with blood vessel visibility)
            skewness — distribution skewness (symmetry of thermal pattern)
        """
        stats = {}

        for name, roi in rois.items():
            grey = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            g    = grey.astype(np.float32)

            # Sobel gradient (thermal boundary sharpness)
            gx   = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy   = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            grad = float(np.sqrt(gx**2 + gy**2).mean())

            # Skewness (manual, scipy-free)
            mean = float(g.mean())
            std  = float(g.std()) + 1e-8
            skew = float(((g - mean) ** 3).mean() / (std ** 3))

            stats[name] = {
                "mean":     float(g.mean()),
                "std":      float(g.std()),
                "max":      float(g.max()),
                "min":      float(g.min()),
                "range":    float(g.max() - g.min()),
                "gradient": grad,
                "skewness": skew,
            }

        return stats

    def differential_analysis(
        self,
        stats: Dict[str, Dict[str, float]],
    ) -> Dict[str, float]:
        """
        Compute inter-ROI temperature differentials.
        These are the primary IR physiological signals for fatigue detection.

        Key differentials (from thermoregulation literature):

        nasal_drop     = forehead_mean - nasal_mean
                         Elevated when >5: sympathetic vasoconstriction
                         → strong stress indicator

        orbital_cool   = global_mean - periorbital_mean
                         Elevated when >4: periorbital cooling
                         → fatigue / parasympathetic rebound

        forehead_rise  = forehead_mean - global_mean
                         Elevated when >3: frontal sympathetic activation
                         → cognitive stress / arousal

        cheek_asym     = |left_cheek_mean - right_cheek_mean|
                         Elevated when >8: facial asymmetry
                         → possible deceptive / masked emotion

        cheek_heat     = mean(cheeks) - global_mean
                         Elevated: emotional flushing → happy / anger

        Returns:
            Dict of named scalar differential values
        """
        if not stats:
            return {}

        # The mouth is left out, so talking and yawning do not move the baseline
        means       = {k: v["mean"] for k, v in stats.items() if k != "perioral"}
        global_mean = float(np.mean(list(means.values())))
        global_std  = float(np.std(list(means.values()))) + 1e-6

        lc = means.get("left_cheek",  global_mean)
        rc = means.get("right_cheek", global_mean)

        return {
            "nasal_drop":    means.get("forehead",    0) - means.get("nasal_tip",   0),
            "orbital_cool":  global_mean - means.get("periorbital", global_mean),
            "forehead_rise": means.get("forehead",    0) - global_mean,
            "cheek_asym":    abs(lc - rc),
            "cheek_heat":    (lc + rc) / 2.0 - global_mean,
            "global_mean":   global_mean,
            "global_std":    global_std,
        }

    def interpret_differentials(
        self, diff: Dict[str, float]
    ) -> Dict[str, str]:
        """
        Plain-language interpretation of thermal differentials.
        Useful for clinical reporting and debugging.
        """
        interp = {}

        nd = diff.get("nasal_drop", 0)
        if nd > 10:
            interp["nasal_drop"] = f"STRONG nasal cooling (ΔT={nd:.1f}) → acute stress"
        elif nd > 5:
            interp["nasal_drop"] = f"Moderate nasal cooling (ΔT={nd:.1f}) → mild stress"
        else:
            interp["nasal_drop"] = f"Normal nasal temperature (ΔT={nd:.1f})"

        oc = diff.get("orbital_cool", 0)
        if oc > 8:
            interp["orbital_cool"] = f"STRONG orbital cooling (ΔT={oc:.1f}) → physical fatigue"
        elif oc > 4:
            interp["orbital_cool"] = f"Moderate orbital cooling (ΔT={oc:.1f}) → early fatigue"
        else:
            interp["orbital_cool"] = f"Normal periorbital temperature (ΔT={oc:.1f})"

        fr = diff.get("forehead_rise", 0)
        if fr > 5:
            interp["forehead_rise"] = f"ELEVATED forehead (ΔT={fr:.1f}) → cognitive activation"
        else:
            interp["forehead_rise"] = f"Normal forehead temperature (ΔT={fr:.1f})"

        ca = diff.get("cheek_asym", 0)
        if ca > 8:
            interp["cheek_asym"] = f"HIGH asymmetry (ΔT={ca:.1f}) → emotional masking?"
        else:
            interp["cheek_asym"] = f"Normal symmetry (ΔT={ca:.1f})"

        return interp

    # ─────────────────────────────────────────────────────────────────────────
    #  Visualisation
    # ─────────────────────────────────────────────────────────────────────────

    def draw_roi_boxes(
        self,
        aligned_face: np.ndarray,
        stats:        Optional[Dict] = None,
        save_path:    Optional[str]  = None,
    ) -> np.ndarray:
        """
        Draw colour-coded ROI bounding boxes on the aligned face.
        Optionally overlays temperature mean.
        """
        vis = aligned_face.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        h, w = vis.shape[:2]

        for name in C.ROI_ORDER:
            nx, ny, nw, nh = C.ROI_DEFS[name]
            color = C.ROI_COLORS[name]
            x1    = int(nx * w);  y1 = int(ny * h)
            x2    = int((nx + nw) * w);  y2 = int((ny + nh) * h)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            if stats and name in stats:
                label = f"{name[:4]}  μ={stats[name]['mean']:.0f}"
            else:
                label = name.replace("_", " ")

            # Background pill for label
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            cv2.rectangle(vis, (x1, max(y1 - lh - 6, 0)),
                          (x1 + lw + 4, max(y1, lh + 6)), color, -1)
            cv2.putText(vis, label, (x1 + 2, max(y1 - 2, lh + 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 0, 0), 1, cv2.LINE_AA)

        if save_path:
            cv2.imwrite(save_path, vis)
        return vis

    def plot_thermal_grid(
        self,
        rois:      Dict[str, np.ndarray],
        stats:     Optional[Dict] = None,
        diff:      Optional[Dict] = None,
        title:     str            = "Thermal ROI Analysis",
        save_path: Optional[str]  = None,
        show:      bool           = False,
    ):
        """
        Publication-quality figure:
        6 ROI patches (inferno colourmap) + ΔT differential bar chart.
        """
        fig = plt.figure(figsize=(18, 4))
        fig.patch.set_facecolor("#0a0a15")

        n = len(C.ROI_ORDER)
        axes = [fig.add_subplot(1, n + 1, i + 1) for i in range(n + 1)]

        for i, name in enumerate(C.ROI_ORDER):
            ax  = axes[i]
            roi = rois.get(name, np.zeros(C.ROI_SIZE, dtype=np.uint8))
            grey = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            im  = ax.imshow(grey, cmap="inferno", vmin=0, vmax=255)
            col = "#{:02x}{:02x}{:02x}".format(*C.ROI_COLORS[name][::-1])
            ax.set_title(name.replace("_", "\n"), color=col,
                         fontsize=8, fontweight="bold", pad=4)

            if stats and name in stats:
                s = stats[name]
                ax.set_xlabel(
                    f"μ={s['mean']:.0f}  σ={s['std']:.1f}\n∇={s['gradient']:.1f}",
                    fontsize=6.5, color="white"
                )
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#0a0a15")

            if i == n - 1:
                cb = plt.colorbar(im, ax=ax, fraction=0.07, pad=0.04)
                cb.ax.yaxis.set_tick_params(color="white")
                plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="white")

        # ΔT differential panel
        ax6 = axes[n]
        ax6.set_facecolor("#0a0a15")
        if diff:
            keys = ["nasal_drop", "orbital_cool", "forehead_rise", "cheek_heat", "cheek_asym"]
            vals = [diff.get(k, 0) for k in keys]
            cols = ["#e74c3c" if v > 0 else "#3498db" for v in vals]
            ax6.barh(keys, vals, color=cols, edgecolor="none")
            ax6.axvline(0, color="white", lw=0.8)
            ax6.set_title("ΔT Diff", fontsize=8, color="white", fontweight="bold")
            ax6.tick_params(colors="white", labelsize=6.5)
            ax6.spines[:].set_color("#333")
        else:
            ax6.text(0.5, 0.5, "No diff data", transform=ax6.transAxes,
                     ha="center", va="center", color="white")

        fig.suptitle(title, color="white", fontsize=11, fontweight="bold", y=1.02)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[ROI] Thermal grid saved → {save_path}")
        if show:
            plt.show()

    def plot_temperature_bars(
        self,
        stats:     Dict[str, Dict[str, float]],
        title:     str = "ROI Temperature Comparison",
        save_path: Optional[str] = None,
        show:      bool = False,
    ):
        """Bar chart comparing mean temperature across all 6 ROIs."""
        names = list(stats.keys())
        means = [stats[n]["mean"] for n in names]
        stds  = [stats[n]["std"]  for n in names]
        cols  = ["#{:02x}{:02x}{:02x}".format(*C.ROI_COLORS[n][::-1]) for n in names]

        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor("#0a0a15")
        ax.set_facecolor("#111125")

        bars = ax.bar(names, means, color=cols, yerr=stds, capsize=5,
                      error_kw={"color": "white", "lw": 1.5}, edgecolor="none")
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + 1,
                    f"{mean:.1f}", ha="center", va="bottom",
                    fontsize=9, color="white", fontweight="bold")

        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.set_ylabel("Intensity (∝ Temperature)", color="white")
        ax.tick_params(colors="white"); ax.spines[:].set_color("#333")
        ax.set_xticklabels([n.replace("_", "\n") for n in names], color="white")
        ax.grid(axis="y", alpha=0.15, color="white")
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
    """Full pipeline demo: detect → align → extract ROIs → analyse → save."""
    from core.face_detection  import IRFaceDetector
    from core.face_alignment  import FaceAligner

    frame = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise FileNotFoundError(image_path)
    if frame.dtype == np.uint16:
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    detector  = IRFaceDetector(yolo_weights)
    aligner   = FaceAligner()
    extractor = ROIExtractor()

    detections = detector.detect(frame)
    if not detections:
        print("[ROI Demo] No faces detected.")
        return

    stem = Path(image_path).stem

    for i, det in enumerate(detections):
        crop    = detector.crop_face(frame, det["box"])
        aligned = aligner.align(crop)

        # Extract ROIs
        rois      = extractor.extract(aligned)
        grey_rois = extractor.extract_grey(aligned)
        enhanced  = extractor.extract_enhanced(aligned)

        # Thermal analysis
        stats     = extractor.thermal_stats(grey_rois)
        diff      = extractor.differential_analysis(stats)
        interp    = extractor.interpret_differentials(diff)

        print(f"\n[ROI] Face {i}:")
        print("  Temperature stats:")
        for name, s in stats.items():
            print(f"    {name:<14} μ={s['mean']:.1f}  σ={s['std']:.1f}  "
                  f"max={s['max']:.0f}  ∇={s['gradient']:.1f}")
        print("  Differentials:")
        for k, v in diff.items():
            print(f"    {k:<18} {v:+.2f}")
        print("  Interpretation:")
        for k, v in interp.items():
            print(f"    {k:<18} {v}")

        # Save ROI boxes visualisation
        roi_vis = extractor.draw_roi_boxes(aligned, stats=stats)
        cv2.imwrite(str(C.OUTPUT_DIR / f"{stem}_face{i}_rois.jpg"), roi_vis)

        # Save thermal grid
        extractor.plot_thermal_grid(
            grey_rois, stats=stats, diff=diff,
            title=f"Thermal ROI — {stem} face {i}",
            save_path=str(C.OUTPUT_DIR / f"{stem}_face{i}_thermal_grid.png"),
        )

        # Save temperature bar chart
        extractor.plot_temperature_bars(
            stats,
            save_path=str(C.OUTPUT_DIR / f"{stem}_face{i}_temp_bars.png"),
        )

        # Save each ROI as image
        for roi_name, roi_img in enhanced.items():
            thermal = ThermalPreprocessor.pseudocolour(roi_img)
            cv2.imwrite(
                str(C.OUTPUT_DIR / f"{stem}_face{i}_{roi_name}.jpg"),
                thermal
            )

    print(f"\n[ROI] All outputs saved to: {C.OUTPUT_DIR}")


def demo_webcam(yolo_weights: str):
    """Live ROI overlay on webcam feed."""
    from core.face_detection import IRFaceDetector
    from core.face_alignment import FaceAligner

    detector  = IRFaceDetector(yolo_weights)
    aligner   = FaceAligner()
    extractor = ROIExtractor()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam")

    print("[ROI Webcam] Running. Q = quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets = detector.detect(frame)
        vis  = frame.copy()

        if dets:
            det     = dets[0]
            crop    = detector.crop_face(frame, det["box"])
            aligned = aligner.align(crop)
            rois    = extractor.extract_grey(aligned)
            stats   = extractor.thermal_stats(rois)
            diff    = extractor.differential_analysis(stats)

            # Draw ROI box overlay on detection
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 2)

            # Show aligned face with ROI boxes — inset bottom-left
            roi_annotated = extractor.draw_roi_boxes(aligned, stats=stats)
            ih, iw = roi_annotated.shape[:2]
            scale  = 180 / max(ih, iw)
            inset  = cv2.resize(roi_annotated, (int(iw*scale), int(ih*scale)))
            fh, fw = frame.shape[:2]
            bx, by = 5, fh - inset.shape[0] - 5
            vis[by:by+inset.shape[0], bx:bx+inset.shape[1]] = inset
            cv2.putText(vis, "Aligned + ROIs", (bx, by - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)

            # Print key thermal differentials
            nd = diff.get("nasal_drop", 0)
            oc = diff.get("orbital_cool", 0)
            cv2.putText(vis, f"Nasal drop: {nd:+.1f}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 150, 50), 1)
            cv2.putText(vis, f"Orbital cool: {oc:+.1f}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 50, 255), 1)

        cv2.imshow("ROI Extraction — Live", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 3 — ROI Extraction + Thermal Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python core/roi_extraction.py --image aligned_face.jpg
  python core/roi_extraction.py --webcam
        """,
    )
    parser.add_argument("--image",   help="Path to image file")
    parser.add_argument("--webcam",  action="store_true")
    parser.add_argument("--weights", default=C.YOLO_WEIGHTS)
    args = parser.parse_args()

    if args.image:
        demo_image(args.image, args.weights)
    elif args.webcam:
        demo_webcam(args.weights)
    else:
        parser.print_help()
