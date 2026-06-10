"""
eval_model.py — Run test evaluation on a saved checkpoint without retraining.

Usage:
    # Round 1 (v1) checkpoint:
    python eval_model.py --model swin --output_dir ./outputs

    # Round 2 (v2) checkpoint:
    python eval_model.py --model swin --output_dir ./outputs_v2 --v2
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from dataset import ChestXray14Dataset, get_transforms
from models import get_model
from utils import log_metrics, AverageMeter

CLASSES = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia"
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       type=str, default="efficientnet",
                   choices=["efficientnet", "vit", "swin", "densenet"])
    p.add_argument("--data_dir",    type=str, default="./data")
    p.add_argument("--output_dir",  type=str, default="./outputs")
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--img_size",    type=int, default=224)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--v2",          action="store_true",
                   help="Load a Round-2 checkpoint (applies add_dropout head and uses threshold=0.60)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    threshold = 0.60 if args.v2 else 0.85

    # Build model with correct head architecture
    model = get_model(args.model, num_classes=14, pretrained=False)

    if args.v2:
        from train_v2 import add_dropout
        model = add_dropout(model, args.model, p=0.4)

    model = model.to(device)

    ckpt_path = os.path.join(args.output_dir, f"{args.model}_best.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} "
          f"(val AUC: {ckpt['metrics']['macro_auc']:.4f})")

    # Test dataset
    if args.v2:
        from train_v2 import get_transforms_v2, patch_clahe_map
        test_tf = get_transforms_v2("val", args.img_size)
    else:
        test_tf = get_transforms("val", args.img_size)

    test_ds = ChestXray14Dataset(args.data_dir, split="test", transform=test_tf)

    if args.v2:
        clahe_dir = os.path.join(args.data_dir, "images_clahe")
        patch_clahe_map(test_ds, clahe_dir)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=True)

    pos_weight = test_ds.get_pos_weight().to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.eval()
    losses = AverageMeter()
    all_probs, all_labels = [], []

    print(f"Running test evaluation (threshold={threshold})...")
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device).float()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            losses.update(loss.item(), imgs.size(0))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    aucs = []
    for i in range(len(CLASSES)):
        if all_labels[:, i].sum() > 0:
            aucs.append(roc_auc_score(all_labels[:, i], all_probs[:, i]))
    macro_auc = np.mean(aucs)

    preds        = (all_probs >= threshold).astype(int)
    macro_f1     = f1_score(all_labels,  preds, average="macro",    zero_division=0)
    weighted_f1  = f1_score(all_labels,  preds, average="weighted", zero_division=0)
    macro_pre    = precision_score(all_labels, preds, average="macro",    zero_division=0)
    macro_rec    = recall_score(all_labels,  preds, average="macro",    zero_division=0)

    print(f"\n{'='*60}")
    print(f"Test Results — {args.model.upper()} {'(v2)' if args.v2 else '(v1)'}")
    print(f"{'='*60}")
    print(f"Test Macro AUC:    {macro_auc:.4f}")
    print(f"Test Macro F1:     {macro_f1:.4f}")
    print(f"Test Weighted F1:  {weighted_f1:.4f}")
    print(f"Test Precision:    {macro_pre:.4f}")
    print(f"Test Recall:       {macro_rec:.4f}")
    print("\nPer-Class AUC:")
    for cls, auc in zip(CLASSES, aucs):
        print(f"  {cls:<22} {auc:.4f}")

    test_metrics = {
        "loss":          losses.avg,
        "macro_auc":     macro_auc,
        "macro_f1":      macro_f1,
        "weighted_f1":   weighted_f1,
        "precision":     macro_pre,
        "recall":        macro_rec,
        "per_class_auc": dict(zip(CLASSES, aucs)),
    }

    class _Args:
        pass

    save_args = _Args()
    save_args.model      = args.model
    save_args.epochs     = ckpt["epoch"]
    save_args.lr         = 1e-4
    save_args.batch_size = args.batch_size

    log_metrics([], test_metrics, save_args, save_dir=args.output_dir)
    print(f"\nResults saved to {args.output_dir}/{args.model}_results.json")


if __name__ == "__main__":
    main()
