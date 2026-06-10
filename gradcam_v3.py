"""
gradcam_v3.py — Grad-CAM Visualization for Experiment III models
Supports all four architectures: EfficientNetV2-S, ViT-B/16, Swin-T, DenseNet-121.
Loads from outputs_v3/ checkpoints (2-layer MLP head via add_dropout).

Target layers:
  EfficientNetV2-S : model.features[-1]          — last FusedMBConv block (7x7 map)
  DenseNet-121     : model.features.denseblock4  — last dense block (7x7 map)
  Swin-T           : model.features[-1]          — last stage (7x7, shape B,H,W,C)
  ViT-B/16         : model.encoder.layers[-1]    — last encoder block (14x14 patches)

Usage:
    python gradcam_v3.py --model efficientnet --num_samples 5
    python gradcam_v3.py --model densenet     --num_samples 5
    python gradcam_v3.py --model swin         --num_samples 5
    python gradcam_v3.py --model vit          --num_samples 5
    python gradcam_v3.py --all                --num_samples 3
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from tqdm import tqdm

from models import get_model
from dataset import ChestXray14Dataset
from train_v3 import add_dropout, get_transforms_v3

CLASSES = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia",
]

MODEL_LABELS = {
    "efficientnet": "EfficientNetV2-S",
    "densenet":     "DenseNet-121",
    "swin":         "Swin-T",
    "vit":          "ViT-B/16",
}


# ── Grad-CAM core ─────────────────────────────────────────────────────────────

class GradCAMV3:
    """
    Gradient-weighted Class Activation Mapping for all four architectures.

    CNN models (EfficientNet, DenseNet): activations are (B, C, H, W).
    Swin Transformer: activations from features[-1] are (B, H, W, C) — permuted.
    ViT-B/16: activations from encoder.layers[-1] are (B, N, D);
              patch tokens 1:197 are reshaped to (B, D, 14, 14).
    """

    def __init__(self, model: torch.nn.Module,
                 target_layer: torch.nn.Module,
                 model_type: str):
        self.model       = model
        self.model_type  = model_type   # 'cnn' | 'swin' | 'vit'
        self.activations = None
        self.gradients   = None
        self._fwd_handle = target_layer.register_forward_hook(self._fwd_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, m, inp, out):
        self.activations = out.detach()

    def _bwd_hook(self, m, grad_inp, grad_out):
        self.gradients = grad_out[0].detach()

    def _to_spatial(self, t: torch.Tensor) -> torch.Tensor:
        """Normalise any activation/gradient tensor to (B, C, H, W)."""
        if self.model_type == "swin":
            # (B, H, W, C) → (B, C, H, W)
            return t.permute(0, 3, 1, 2).contiguous()
        elif self.model_type == "vit":
            B, N, D = t.shape
            side = int((N - 1) ** 0.5)   # 14 for ViT-B/16 at 224 px
            patches = t[:, 1:, :]         # drop CLS token → (B, 196, D)
            return patches.permute(0, 2, 1).reshape(B, D, side, side).contiguous()
        return t   # already (B, C, H, W) for CNN models

    def __call__(self, img_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        x = img_tensor.unsqueeze(0).requires_grad_(True)

        logits = self.model(x)
        self.model.zero_grad()
        logits[0, class_idx].backward()

        act  = self._to_spatial(self.activations)   # (1, C, H, W)
        grad = self._to_spatial(self.gradients)      # (1, C, H, W)

        weights = grad.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * act).sum(dim=1).squeeze()       # (H, W)
        cam = F.relu(cam).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


# ── Helpers ───────────────────────────────────────────────────────────────────

def overlay_heatmap(img_np: np.ndarray, cam: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """Resize CAM to image resolution and blend as jet colormap."""
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8))
             .resize((img_np.shape[1], img_np.shape[0]), Image.BILINEAR)
    ) / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]
    blend   = (1 - alpha) * img_np / 255.0 + alpha * heatmap
    return (np.clip(blend, 0, 1) * 255).astype(np.uint8)


def correlation_score(probs: np.ndarray, label: np.ndarray) -> float:
    """Mean P(positive classes) − mean P(negative classes). Skip No-Finding."""
    pos = label == 1.0
    neg = label == 0.0
    if not pos.any():
        return -1.0
    return float(probs[pos].mean() - probs[neg].mean())


def get_target_layer(model: torch.nn.Module, name: str):
    """Return (target_layer, model_type_str) for each architecture."""
    if name == "efficientnet":
        return model.features[-1], "cnn"
    elif name == "densenet":
        return model.features.denseblock4, "cnn"
    elif name == "swin":
        return model.features[-1], "swin"
    elif name == "vit":
        return model.encoder.layers[-1], "vit"
    raise ValueError(f"Unknown model: {name}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_gradcam(model_name: str, args, device: torch.device):
    label = MODEL_LABELS[model_name]
    print(f"\n{'='*62}\n  Grad-CAM: {label}\n{'='*62}")

    # Build model with 2-layer MLP head (same as train_v3.py)
    model = get_model(model_name, num_classes=14, pretrained=False)
    model = add_dropout(model, model_name, p=0.4)
    model = model.to(device)

    # Load Experiment III checkpoint
    ckpt_path = os.path.join(args.checkpoint_dir, f"{model_name}_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] Checkpoint not found: {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    epoch_saved = ckpt.get("epoch", "?")
    print(f"  Loaded {ckpt_path}  (saved at epoch {epoch_saved})")

    # Test dataset (same transforms as Experiment III evaluation)
    test_tf = get_transforms_v3("val", args.img_size)
    test_ds = ChestXray14Dataset(args.data_dir, split="test", transform=test_tf)

    # Attach Grad-CAM hooks
    target_layer, model_type = get_target_layer(model, model_name)
    gcam = GradCAMV3(model, target_layer, model_type)

    # Score a random candidate pool
    pool_size   = min(args.pool, len(test_ds))
    pool_idx    = random.sample(range(len(test_ds)), pool_size)

    print(f"  Scoring {pool_size} candidates to find top {args.num_samples}...")
    scored = []
    model.eval()

    for idx in tqdm(pool_idx, unit="img", dynamic_ncols=True, leave=False):
        img_tensor, label = test_ds[idx]
        lbl_np = label.numpy()
        with torch.no_grad():
            logits = model(img_tensor.unsqueeze(0).to(device))
            probs  = torch.sigmoid(logits).cpu().numpy()[0]
        score = correlation_score(probs, lbl_np)
        if score > 0.10:
            scored.append((score, idx, probs, lbl_np))

    scored.sort(key=lambda x: x[0], reverse=True)
    best = scored[:args.num_samples]

    if not best:
        print("  [WARN] No samples with positive correlation found. "
              "Try --pool with a larger value.")
        gcam.remove_hooks()
        return

    # Output directory
    out_dir = os.path.join(args.output_dir, f"gradcam_{model_name}")
    os.makedirs(out_dir, exist_ok=True)

    # Generate figures
    for rank, (score, idx, probs, lbl_np) in enumerate(best, 1):
        fname    = test_ds.df.iloc[idx]["Image Index"]
        raw_path = test_ds._img_map.get(fname)
        img_np   = np.array(
            Image.open(raw_path).convert("RGB")
                 .resize((args.img_size, args.img_size))
        )

        gt_classes  = [CLASSES[i] for i, v in enumerate(lbl_np) if v == 1.0]
        top_indices = np.argsort(probs)[-args.top_k:][::-1]

        print(f"\n  [{rank}/{len(best)}] {fname}  (correlation={score:.3f})")
        print(f"    GT: {', '.join(gt_classes)}")
        for ri, ci in enumerate(top_indices, 1):
            mark = "✓" if lbl_np[ci] == 1.0 else " "
            print(f"    {ri}. {CLASSES[ci]:<22}  p={probs[ci]:.3f}  {mark}")

        img_tensor, _ = test_ds[idx]
        img_tensor = img_tensor.to(device)

        n_panels = len(top_indices) + 1
        fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4.2))

        # Panel 0: original radiograph
        axes[0].imshow(img_np, cmap="gray")
        gt_str = "\n".join(gt_classes) if gt_classes else "No Finding"
        axes[0].set_title(f"Original\nGT: {gt_str}", fontsize=8)
        axes[0].axis("off")

        # Panels 1-N: Grad-CAM per top-k predicted class
        for ax, ci in zip(axes[1:], top_indices):
            try:
                cam     = gcam(img_tensor, int(ci))
                overlay = overlay_heatmap(img_np, cam, alpha=0.45)
                ax.imshow(overlay)
                mark = "✓" if lbl_np[ci] == 1.0 else "✗"
                ax.set_title(
                    f"{CLASSES[ci]} {mark}\np = {probs[ci]:.3f}", fontsize=9
                )
            except Exception as exc:
                ax.text(0.5, 0.5, f"Error\n{exc}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="red")
            ax.axis("off")

        fig.suptitle(f"Grad-CAM — {label}  |  Experiment III",
                     fontsize=10, fontweight="bold")
        plt.tight_layout()

        stem      = fname.replace(".png", "")
        save_path = os.path.join(out_dir, f"{stem}_gradcam.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Saved → {save_path}")

    gcam.remove_hooks()
    print(f"\n  All Grad-CAMs saved → {out_dir}/")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Grad-CAM for Experiment III models (outputs_v3 checkpoints)"
    )
    parser.add_argument("--model",          type=str, default=None,
                        choices=list(MODEL_LABELS.keys()),
                        help="Single model to process")
    parser.add_argument("--all",            action="store_true",
                        help="Process all four models sequentially")
    parser.add_argument("--data_dir",       type=str, default="./data")
    parser.add_argument("--checkpoint_dir", type=str, default="./outputs_v3")
    parser.add_argument("--output_dir",     type=str, default="./outputs_v3")
    parser.add_argument("--num_samples",    type=int, default=5,
                        help="Number of best-correlated images to visualize")
    parser.add_argument("--top_k",          type=int, default=3,
                        help="Number of top-predicted classes to show per image")
    parser.add_argument("--pool",           type=int, default=600,
                        help="Candidate pool size")
    parser.add_argument("--img_size",       type=int, default=224)
    parser.add_argument("--seed",           type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.all:
        models_to_run = ["efficientnet", "densenet", "swin", "vit"]
    elif args.model:
        models_to_run = [args.model]
    else:
        parser.error("Provide --model <name> or --all")
        return

    for m in models_to_run:
        run_gradcam(m, args, device)

    print("\nDone.")


if __name__ == "__main__":
    main()
