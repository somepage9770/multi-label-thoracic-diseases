"""
utils.py — Helper functions
  · AverageMeter      — running loss tracker
  · save_checkpoint   — save model state
  · log_metrics       — save JSON + CSV results for paper
  · GradCAM           — visualize what each model focuses on
"""

import os
import json
import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ── Metrics & Checkpointing ───────────────────────────────────────────────────

class AverageMeter:
    """Keeps a running average of a scalar."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0
        self.avg   = 0
        self.sum   = 0
        self.count = 0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({
        "epoch":        epoch,
        "model_state":  model.state_dict(),
        "optim_state":  optimizer.state_dict(),
        "metrics":      metrics,
    }, path)


def log_metrics(history: list, test_metrics: dict, args, save_dir: str):
    """Persist training history and final test results."""
    os.makedirs(save_dir, exist_ok=True)

    # JSON with everything
    results = {
        "model":       args.model,
        "epochs":      args.epochs,
        "lr":          args.lr,
        "batch_size":  args.batch_size,
        "history":     history,
        "test":        test_metrics,
    }
    json_path = os.path.join(save_dir, f"{args.model}_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # CSV summary for easy comparison across models
    csv_path = os.path.join(save_dir, "comparison_table.csv")
    row = {
        "model":        args.model,
        "macro_auc":    round(test_metrics["macro_auc"], 4),
        "macro_f1":     round(test_metrics["macro_f1"],  4),
        "precision":    round(test_metrics["precision"],  4),
        "recall":       round(test_metrics["recall"],     4),
    }
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"\nResults saved → {json_path}")
    print(f"Comparison table → {csv_path}")


def plot_training_curves(history: list, model_name: str, save_dir: str):
    """Plot loss and AUC curves and save as PNG for the paper."""
    epochs     = [h["epoch"]      for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_auc    = [h["macro_auc"]  for h in history]
    val_f1     = [h["macro_f1"]   for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].set_title(f"{model_name} — Training Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE Loss")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs, val_auc, marker="s", label="Val AUC")
    axes[1].plot(epochs, val_f1,  marker="^", label="Val F1",  linestyle="--")
    axes[1].set_title(f"{model_name} — Validation Metrics")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    out = os.path.join(save_dir, f"{model_name}_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Training curves saved → {out}")


# ── GradCAM ───────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Works for CNN-based models (EfficientNet).
    For ViT / Swin use attention rollout instead (see attention_rollout.py).

    Usage:
        gcam = GradCAM(model, target_layer=model.features[-1])
        heatmap = gcam(image_tensor, class_idx=3)   # class 3 = Infiltration
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, __, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Global average pool of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1).squeeze()
        cam     = F.relu(cam)
        cam     = cam.cpu().numpy()
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_heatmap(original_img: np.ndarray, cam: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """Resize CAM to image size and overlay as a heatmap."""
    from PIL import Image
    cam_resized = np.array(Image.fromarray(np.uint8(cam * 255))
                           .resize((original_img.shape[1], original_img.shape[0]),
                                   Image.BILINEAR)) / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]   # RGB
    overlay = (1 - alpha) * original_img / 255.0 + alpha * heatmap
    return (overlay * 255).astype(np.uint8)


def visualize_gradcam(model, image_tensor, original_img_np,
                      class_names, class_indices, target_layer,
                      save_path="gradcam.png"):
    """
    Generate GradCAM overlays for a list of class indices.
    Saves a figure with one panel per disease.
    """
    gcam = GradCAM(model, target_layer)
    n    = len(class_indices)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4))

    axes[0].imshow(original_img_np)
    axes[0].set_title("Original"); axes[0].axis("off")

    for ax, idx in zip(axes[1:], class_indices):
        cam     = gcam(image_tensor.unsqueeze(0), class_idx=idx)
        overlay = overlay_heatmap(original_img_np, cam)
        ax.imshow(overlay)
        ax.set_title(class_names[idx], fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"GradCAM saved → {save_path}")
