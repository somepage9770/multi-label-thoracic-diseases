"""
gradcam_compare.py — Grad-CAM for ONE image across all 4 Experiment III models.
Saves figures/gradcam_compare_{model}.png for the paper comparison figure.

Usage:
    python gradcam_compare.py --image 00026412_037.png
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from models import get_model
from dataset import ChestXray14Dataset
from train_v3 import add_dropout, get_transforms_v3
from gradcam_v3 import GradCAMV3, overlay_heatmap, get_target_layer, CLASSES, MODEL_LABELS

MODELS = ["efficientnet", "densenet", "swin", "vit"]


def run_one_model(model_name, img_tensor, img_np, lbl_np, device,
                  checkpoint_dir, top_k=3):
    model = get_model(model_name, num_classes=14, pretrained=False)
    model = add_dropout(model, model_name, p=0.4)
    model = model.to(device)

    ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    top_idx = np.argsort(probs)[-top_k:][::-1]

    print(f"\n  {MODEL_LABELS[model_name]}")
    gt_names = [CLASSES[i] for i, v in enumerate(lbl_np) if v == 1.0]
    print(f"  GT: {', '.join(gt_names)}")
    for ci in top_idx:
        mark = "✓" if lbl_np[ci] == 1.0 else "✗"
        print(f"    {CLASSES[ci]:<22} p={probs[ci]:.3f}  {mark}")

    target_layer, model_type = get_target_layer(model, model_name)
    gcam = GradCAMV3(model, target_layer, model_type)

    n_panels = top_k + 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4.2))

    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title(f"Original\nGT: {', '.join(gt_names)}", fontsize=8)
    axes[0].axis("off")

    for ax, ci in zip(axes[1:], top_idx):
        try:
            cam = gcam(img_tensor.to(device), int(ci))
            overlay = overlay_heatmap(img_np, cam, alpha=0.45)
            ax.imshow(overlay)
            gt_tag = " (GT)" if lbl_np[ci] == 1.0 else ""
            ax.set_title(f"{CLASSES[ci]}{gt_tag}\np={probs[ci]:.3f}", fontsize=9)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error\n{exc}", ha="center", va="center",
                    transform=ax.transAxes, fontsize=7, color="red")
        ax.axis("off")

    fig.suptitle(f"Grad-CAM — {MODEL_LABELS[model_name]}  |  Experiment III",
                 fontsize=10, fontweight="bold")
    plt.tight_layout()
    gcam.remove_hooks()
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Grad-CAM for one image across all 4 Exp-III models"
    )
    parser.add_argument("--image",          type=str, required=True,
                        help="Image filename, e.g. 00026412_037.png")
    parser.add_argument("--data_dir",       type=str, default="./data")
    parser.add_argument("--checkpoint_dir", type=str, default="./outputs_v3")
    parser.add_argument("--img_size",       type=int, default=224)
    parser.add_argument("--top_k",          type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Image:  {args.image}\n")

    test_tf = get_transforms_v3("val", args.img_size)
    test_ds = ChestXray14Dataset(args.data_dir, split="test", transform=test_tf)

    # Find positional index of the requested image
    df = test_ds.df.reset_index(drop=True)
    matches = df[df["Image Index"] == args.image]
    if matches.empty:
        raise ValueError(f"'{args.image}' not found in the test split.")
    pos = matches.index[0]

    img_tensor, label = test_ds[pos]
    lbl_np = label.numpy()

    raw_path = test_ds._img_map.get(args.image)
    if raw_path is None:
        raise FileNotFoundError(f"Image file not found in _img_map: {args.image}")
    img_np = np.array(
        Image.open(raw_path).convert("RGB").resize((args.img_size, args.img_size))
    )

    os.makedirs("figures", exist_ok=True)

    for model_name in MODELS:
        ckpt_path = os.path.join(args.checkpoint_dir, f"{model_name}_best.pth")
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] {model_name}: checkpoint not found at {ckpt_path}")
            continue

        fig = run_one_model(model_name, img_tensor, img_np, lbl_np,
                            device, args.checkpoint_dir, args.top_k)
        out = f"figures/gradcam_compare_{model_name}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out}")

    print("\nDone.")


if __name__ == "__main__":
    main()
