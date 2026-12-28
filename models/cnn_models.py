"""
models/cnn_models.py
====================
STAGE 5a — Deep Learning Emotion Classifiers

Implements and compares 4 architectures:
  ┌────────────────┬──────────────────────────────────────────────┐
  │ Architecture   │ Description                                   │
  ├────────────────┼──────────────────────────────────────────────┤
  │ SimpleCNN      │ 4-block baseline — fastest, fewest params    │
  │ ResNet18       │ Residual skip connections — best for IR      │
  │ ResNet50       │ Deeper residual — best accuracy, more VRAM   │
  │ EfficientNetB0 │ Compound scaling — best param efficiency     │
  └────────────────┴──────────────────────────────────────────────┘

All models:
  • Single-channel (greyscale IR) input
  • 7-class emotion output (Configured via config.py)
  • ImageNet-pretrained weights (averaged for 1-ch adaption)
  • AdamW + CosineAnnealingLR + label smoothing

Run standalone:
  python models/cnn_models.py --train data/terravic --arch ResNet18
  python models/cnn_models.py --eval  data/terravic --weights saved_models/ResNet18.pt
  python models/cnn_models.py --gradcam face.jpg    --weights saved_models/ResNet18.pt
"""

import os
import sys
import cv2
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, random_split

import config as C


# ─────────────────────────────────────────────────────────────────────────────
#  Shared image transforms
# ─────────────────────────────────────────────────────────────────────────────

def build_transforms(augment: bool = False) -> T.Compose:
    ops = [T.ToPILImage(), T.Resize((C.CNN_INPUT, C.CNN_INPUT))]
    if augment:
        ops += [
            T.RandomHorizontalFlip(0.5),
            T.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.88, 1.12)),
            T.RandomAutocontrast(p=0.3),
            T.RandomAdjustSharpness(2, p=0.25),
        ]
    ops += [T.ToTensor(), T.Normalize([0.5] * C.CNN_IN_CH, [0.5] * C.CNN_IN_CH)]
    return T.Compose(ops)


# ─────────────────────────────────────────────────────────────────────────────
#  Base class
# ─────────────────────────────────────────────────────────────────────────────

class IREmotionModel(nn.Module):
    """
    Common interface: preprocess(), predict_proba(), save(), load(), n_params()
    All 4 architectures inherit from this.
    """

    EMOTIONS = C.EMOTIONS

    def __init__(self, in_channels: int = C.CNN_IN_CH):
        super().__init__()
        self.in_channels = in_channels
        self._train_tf   = build_transforms(augment=True)
        self._eval_tf    = build_transforms(augment=False)

    def preprocess(self, face: np.ndarray, training: bool = False) -> torch.Tensor:
        """numpy face crop → (1, C, H, W) tensor."""
        if face.ndim == 3 and self.in_channels == 1:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        elif face.ndim == 2 and self.in_channels == 3:
            face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
        tf = self._train_tf if training else self._eval_tf
        return tf(face).unsqueeze(0)

    @torch.no_grad()
    def predict_proba(self, face: np.ndarray) -> Dict[str, float]:
        """Return {emotion: probability} for a single face image."""
        self.eval()
        x     = self.preprocess(face, training=False)
        probs = F.softmax(self(x)[0], dim=0).cpu().numpy()
        return {e: float(p) for e, p in zip(self.EMOTIONS, probs)}

    @torch.no_grad()
    def predict_top(self, face: np.ndarray) -> Tuple[str, float]:
        """Return (top_emotion, probability)."""
        probs = self.predict_proba(face)
        top   = max(probs, key=probs.get)
        return top, probs[top]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "arch":        self.__class__.__name__,
            "in_channels": self.in_channels,
            "num_classes": C.N_EMOTIONS,
            "state_dict":  self.state_dict(),
        }, path)
        print(f"[{self.__class__.__name__}] Saved → {path}")

    @classmethod
    def load_from(cls, path: str, **kwargs) -> "IREmotionModel":
        ckpt = torch.load(path, map_location="cpu")
        model = cls(in_channels=ckpt.get("in_channels", 1), **kwargs)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        print(f"[{cls.__name__}] Loaded ← {path}")
        return model

    @staticmethod
    def _adapt_first_conv(base_conv: nn.Conv2d, in_channels: int,
                          pretrained: bool) -> nn.Conv2d:
        """Replace first conv layer for in_channels ≠ 3, averaging pretrained weights."""
        if in_channels == 3:
            return base_conv
        new_conv = nn.Conv2d(
            in_channels, base_conv.out_channels,
            base_conv.kernel_size, base_conv.stride,
            base_conv.padding, bias=False
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.data = \
                    base_conv.weight.data.mean(dim=1, keepdim=True).repeat(
                        1, in_channels, 1, 1) / in_channels
        return new_conv


# ─────────────────────────────────────────────────────────────────────────────
#  Architecture 1: SimpleCNN (Baseline)
# ─────────────────────────────────────────────────────────────────────────────

class SimpleCNN(IREmotionModel):
    """
    4-block CNN baseline.
    Channels: 1 → 32 → 64 → 128 → 256 → FC(128) → FC(9)
    Use this to establish a baseline before trying ResNet.
    """

    def __init__(self, num_classes: int = C.N_EMOTIONS, in_channels: int = C.CNN_IN_CH,
                 pretrained: bool = False):
        super().__init__(in_channels)

        def block(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(0.1),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(C.CNN_DROPOUT),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        print(f"[SimpleCNN] params={self.n_params():,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────────────────────────
#  Architecture 2: ResNet18
# ─────────────────────────────────────────────────────────────────────────────

class ResNet18(IREmotionModel):
    """
    ResNet-18 adapted for single-channel IR.
    Recommended: best balance of speed + accuracy for IR emotion.
    ~11M parameters. Trains in ~15 min on GPU (40 epochs, batch=32).
    """

    def __init__(self, num_classes: int = C.N_EMOTIONS, in_channels: int = C.CNN_IN_CH,
                 pretrained: bool = True):
        super().__init__(in_channels)

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base    = tv_models.resnet18(weights=weights)

        # Adapt first conv for single-channel IR
        base.conv1 = self._adapt_first_conv(base.conv1, in_channels, pretrained)

        # Replace classifier
        feat_dim = base.fc.in_features
        base.fc  = nn.Sequential(
            nn.Dropout(C.CNN_DROPOUT),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
        self.net = base
        print(f"[ResNet18] params={self.n_params():,} | pretrained={pretrained}")

    def forward(self, x): return self.net(x)

    def get_layer4(self) -> nn.Module:
        """Return layer4 for GradCAM targeting."""
        return self.net.layer4


# ─────────────────────────────────────────────────────────────────────────────
#  Architecture 3: ResNet50
# ─────────────────────────────────────────────────────────────────────────────

class ResNet50(IREmotionModel):
    """
    ResNet-50 — deeper bottleneck blocks.
    Use for large datasets (>5K images/class). ~25M params.
    Better accuracy than ResNet18 at cost of 3× slower training.
    """

    def __init__(self, num_classes: int = C.N_EMOTIONS, in_channels: int = C.CNN_IN_CH,
                 pretrained: bool = True):
        super().__init__(in_channels)

        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base    = tv_models.resnet50(weights=weights)
        base.conv1 = self._adapt_first_conv(base.conv1, in_channels, pretrained)

        feat_dim = base.fc.in_features
        base.fc  = nn.Sequential(
            nn.Dropout(C.CNN_DROPOUT),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )
        self.net = base
        print(f"[ResNet50] params={self.n_params():,} | pretrained={pretrained}")

    def forward(self, x): return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
#  Architecture 4: EfficientNetB0
# ─────────────────────────────────────────────────────────────────────────────

class EfficientNetB0(IREmotionModel):
    """
    EfficientNet-B0 — compound scaling (depth × width × resolution).
    ~5.3M params. Best accuracy/parameter ratio. Good for edge deployment.
    Slower than ResNet18 per epoch but fewer epochs needed.
    """

    def __init__(self, num_classes: int = C.N_EMOTIONS, in_channels: int = C.CNN_IN_CH,
                 pretrained: bool = True):
        super().__init__(in_channels)

        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base    = tv_models.efficientnet_b0(weights=weights)

        if in_channels != 3:
            old_conv = base.features[0][0]
            base.features[0][0] = self._adapt_first_conv(old_conv, in_channels, pretrained)

        feat_dim = base.classifier[1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(C.CNN_DROPOUT),
            nn.Linear(feat_dim, num_classes),
        )
        self.net = base
        print(f"[EfficientNetB0] params={self.n_params():,} | pretrained={pretrained}")

    def forward(self, x): return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
#  Factory function
# ─────────────────────────────────────────────────────────────────────────────

ARCH_REGISTRY = {
    "SimpleCNN":      SimpleCNN,
    "ResNet18":       ResNet18,
    "ResNet50":       ResNet50,
    "EfficientNetB0": EfficientNetB0,
}

def build_model(arch: str = "ResNet18", pretrained: bool = True) -> IREmotionModel:
    """
    Build any supported model by name.
    Args:
        arch: "SimpleCNN" | "ResNet18" | "ResNet50" | "EfficientNetB0"
    """
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Choose from: {list(ARCH_REGISTRY)}")
    return ARCH_REGISTRY[arch](pretrained=pretrained)


# ─────────────────────────────────────────────────────────────────────────────
#  Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Shows WHICH spatial regions the model attends to for each emotion.
    Use this to verify the model focuses on physiologically correct regions.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model      = model
        self._activations = None
        self._gradients   = None

        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self._activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def compute(
        self,
        face:      np.ndarray,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Compute GradCAM heatmap for a face image.

        Args:
            face:      raw face crop (numpy)
            class_idx: emotion index to explain (None = argmax)

        Returns:
            (heatmap, class_idx)
            heatmap: float32 [0,1] array, same size as face
        """
        self.model.eval()
        x = self.model.preprocess(face, training=False)

        out = self.model(x)
        if class_idx is None:
            class_idx = int(out.argmax(dim=1))

        self.model.zero_grad()
        out[0, class_idx].backward()

        # Global average pooling over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self._activations).sum(dim=1).squeeze()
        cam     = F.relu(cam).cpu().numpy()
        cam     = cv2.resize(cam, (face.shape[1], face.shape[0]))

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        return cam.astype(np.float32), class_idx

    def overlay(
        self,
        face:    np.ndarray,
        heatmap: np.ndarray,
        alpha:   float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Overlay heatmap on face image for visualisation."""
        h, w = face.shape[:2]
        heat_uint8 = (heatmap * 255).astype(np.uint8)
        heat_col   = cv2.applyColorMap(cv2.resize(heat_uint8, (w, h)), colormap)
        base = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR) if face.ndim == 2 else face
        return cv2.addWeighted(base, 1 - alpha, heat_col, alpha, 0)


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────────────────────

class IREmotionDataset(Dataset):
    """
    IR/thermal face emotion dataset loader.
    Directory layout:
        root/
          angry/    img001.jpg  img002.png  …
          happy/    …
    """
    EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    def __init__(
        self,
        root:       str,
        transform:  Optional[T.Compose] = None,
        augment:    bool = False,
        max_per_cls: int = 5000,
    ):
        self.root        = Path(root)
        self.transform   = transform or build_transforms(augment)
        self.samples: List[Tuple[Path, int]] = []
        self.class_names: List[str] = []
        self._scan(max_per_cls)

    def _scan(self, max_per_cls: int):
        # CRITICAL FIX: Only iterate over subdirectories matching active config emotions
        # Lowercase comparisons prevent accidental naming mismatches
        valid_emotions = [e.lower() for e in C.EMOTIONS]
        class_dirs = sorted([d for d in self.root.iterdir() if d.is_dir() and d.name.lower() in valid_emotions])
        
        for idx, cls_dir in enumerate(class_dirs):
            self.class_names.append(cls_dir.name.lower())
            imgs = [p for p in cls_dir.iterdir()
                    if p.suffix.lower() in self.EXTS][:max_per_cls]
            for img_path in imgs:
                self.samples.append((img_path, idx))
        print(f"[Dataset] {len(self.samples)} images | classes: {self.class_names}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            img = np.zeros((64, 64), dtype=np.uint8)
        if img.dtype == np.uint16:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if C.CNN_IN_CH == 1:
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return self.transform(img), label


# ─────────────────────────────────────────────────────────────────────────────
#  Trainer
# ─────────────────────────────────────────────────────────────────────────────

class CNNTrainer:
    """
    Full training loop for any IREmotionModel.
    Features:
      • AdamW + CosineAnnealingLR
      • Label smoothing (handles thermal noise)
      • Mixed precision (GPU)
      • Early stopping
      • Auto-saves best model
    """

    def __init__(
        self,
        model:     IREmotionModel,
        save_path: str,
        device:    str  = "cuda" if torch.cuda.is_available() else "cpu",
        lr:        float = C.CNN_LR,
        epochs:    int   = C.CNN_EPOCHS,
        patience:  int   = 10,
    ):
        self.model     = model.to(device)
        self.save_path = save_path
        self.device    = device
        self.epochs    = epochs
        self.patience  = patience

        self.optim    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.sched    = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=epochs, eta_min=lr * 0.01)
        self.crit     = nn.CrossEntropyLoss(label_smoothing=0.10)
        self.scaler   = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> Dict[str, List[float]]:
        best_acc   = 0.0
        no_improve = 0

        print(f"[Trainer] Device={self.device} | "
              f"Model={self.model.__class__.__name__} | "
              f"Params={self.model.n_params():,}")

        for epoch in range(1, self.epochs + 1):
            tr_loss, tr_acc = self._epoch(train_loader, training=True)
            vl_loss, vl_acc = self._epoch(val_loader,   training=False)
            self.sched.step()

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(vl_acc)

            print(f"  Epoch {epoch:3d}/{self.epochs} | "
                  f"train loss={tr_loss:.4f} acc={tr_acc:.3f} | "
                  f"val loss={vl_loss:.4f} acc={vl_acc:.3f}")

            if vl_acc > best_acc:
                best_acc   = vl_acc
                no_improve = 0
                self.model.save(self.save_path)
                print(f"  ✓ Best saved (val_acc={vl_acc:.4f})")
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"  Early stop @ epoch {epoch}")
                    break

        print(f"[Trainer] Done. Best val_acc={best_acc:.4f}")
        return self.history

    def _epoch(
        self, loader: DataLoader, training: bool
    ) -> Tuple[float, float]:
        self.model.train(training)
        total_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if training else torch.no_grad()

        with ctx:
            for imgs, labels in loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                if training:
                    self.optim.zero_grad()
                with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                    out  = self.model(imgs)
                    loss = self.crit(out, labels)
                if training:
                    self.scaler.scale(loss).backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optim)
                    self.scaler.update()
                total_loss += loss.item() * len(imgs)
                correct    += (out.argmax(1) == labels).sum().item()
                total      += len(imgs)

        return total_loss / max(total, 1), correct / max(total, 1)

    def plot_history(self, save_path: Optional[str] = None, show: bool = False):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor("#0a0a15")
        for ax, (m1, m2, title) in zip(axes, [
            ("train_loss", "val_loss", "Loss"),
            ("train_acc",  "val_acc",  "Accuracy"),
        ]):
            ax.plot(self.history[m1], label="Train", color="#3498db")
            ax.plot(self.history[m2], label="Val",   color="#e74c3c")
            ax.set_title(f"{self.model.__class__.__name__} — {title}",
                         color="white", fontweight="bold")
            ax.set_xlabel("Epoch", color="white")
            ax.set_facecolor("#111125")
            ax.tick_params(colors="white")
            ax.legend(facecolor="#1a1a2e", labelcolor="white")
            ax.grid(alpha=0.2, color="white")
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN Emotion Classifiers")
    parser.add_argument("--train",   help="Dataset root for training")
    parser.add_argument("--eval",    help="Dataset root for evaluation")
    parser.add_argument("--predict", help="Image path for single prediction")
    parser.add_argument("--gradcam", help="Image path for GradCAM")
    parser.add_argument("--weights", default="", help="Saved model .pt path")
    parser.add_argument("--arch",    default="ResNet18",
                        choices=list(ARCH_REGISTRY))
    parser.add_argument("--epochs",  type=int, default=C.CNN_EPOCHS)
    parser.add_argument("--batch",   type=int, default=C.CNN_BATCH)
    parser.add_argument("--no_pretrain", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.train:
        ds  = IREmotionDataset(args.train, augment=True)
        n   = len(ds)
        nv  = int(n * 0.15); nt = n - nv
        train_ds, val_ds = random_split(ds, [nt, nv],
                                        generator=torch.Generator().manual_seed(42))
        val_ds.dataset.transform = build_transforms(augment=False)
        train_l = DataLoader(train_ds, batch_size=args.batch,
                             shuffle=True, num_workers=2, pin_memory=True)
        val_l   = DataLoader(val_ds,   batch_size=args.batch,
                             shuffle=False, num_workers=2, pin_memory=True)

        model   = build_model(args.arch, pretrained=not args.no_pretrain)
        sp      = str(C.MODEL_DIR / f"{args.arch}.pt")
        trainer = CNNTrainer(model, save_path=sp, device=device, epochs=args.epochs)
        history = trainer.train(train_l, val_l)
        trainer.plot_history(
            save_path=str(C.OUTPUT_DIR / f"{args.arch}_training.png"))

    elif args.predict and args.weights:
        model = build_model(args.arch, pretrained=False)
        model.load_state_dict(torch.load(args.weights, map_location="cpu")["state_dict"])
        face  = cv2.imread(args.predict)
        probs = model.predict_proba(face)
        print(f"\nPrediction for: {args.predict}")
        for e, p in sorted(probs.items(), key=lambda x: -x[1]):
            bar = "█" * int(p * 30)
            print(f"  {e:<12} {bar:<30} {p:.4f}")

    elif args.gradcam and args.weights:
        model  = build_model(args.arch, pretrained=False)
        model.load_state_dict(torch.load(args.weights, map_location="cpu")["state_dict"])
        target = model.get_layer4() if hasattr(model, "get_layer4") \
                 else list(model.net.children())[-3]
        cam    = GradCAM(model, target)
        face   = cv2.imread(args.gradcam)
        hmap, cls_idx = cam.compute(face)
        overlay = cam.overlay(face, hmap)
        out_path = str(C.OUTPUT_DIR / "gradcam.jpg")
        cv2.imwrite(out_path, overlay)
        print(f"GradCAM saved → {out_path}")
        print(f"Explained class: {C.EMOTIONS[cls_idx]} (idx={cls_idx})")

    else:
        parser.print_help()