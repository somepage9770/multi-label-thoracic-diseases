"""
Multi-Label Thoracic Disease Classification — NIH ChestX-ray14
Models: EfficientNetV2, ViT, Swin Transformer
Author: Max Georges Sainte Guzmán
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from dataset import ChestXray14Dataset, get_transforms
from models import get_model
from utils import save_checkpoint, AverageMeter, log_metrics

# ── Disease labels ──────────────────────────────────────────────────────────
CLASSES = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia"
]
NUM_CLASSES = len(CLASSES)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      type=str, default="efficientnet",
                        choices=["efficientnet", "vit", "swin", "densenet"])
    parser.add_argument("--data_dir",   type=str, default="./data")
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--img_size",   type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--seed",       type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, use_amp=True, epoch=0, total_epochs=0):
    model.train()
    losses = AverageMeter()

    bar = tqdm(loader, desc=f"  Train [{epoch:02d}/{total_epochs}]",
               unit="batch", leave=False, dynamic_ncols=True)

    for imgs, labels in bar:
        imgs, labels = imgs.to(device), labels.to(device).float()

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses.update(loss.item(), imgs.size(0))
        bar.set_postfix(loss=f"{losses.avg:.4f}")

    return losses.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="   Val"):
    model.eval()
    losses = AverageMeter()
    all_probs, all_labels = [], []

    bar = tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True)

    for imgs, labels in bar:
        imgs, labels = imgs.to(device), labels.to(device).float()
        logits = model(imgs)
        loss = criterion(logits, labels)
        losses.update(loss.item(), imgs.size(0))

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())
        bar.set_postfix(loss=f"{losses.avg:.4f}")

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # AUC-ROC per class and macro
    aucs = []
    for i in range(NUM_CLASSES):
        if all_labels[:, i].sum() > 0:          # skip classes with no positives
            aucs.append(roc_auc_score(all_labels[:, i], all_probs[:, i]))
    macro_auc = np.mean(aucs)

    # F1 / Precision / Recall at threshold 0.5
    preds = (all_probs >= 0.85).astype(int)
    macro_f1  = f1_score(all_labels,  preds, average="macro",  zero_division=0)
    macro_pre = precision_score(all_labels, preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_labels,  preds, average="macro", zero_division=0)

    metrics = {
        "loss":      losses.avg,
        "macro_auc": macro_auc,
        "macro_f1":  macro_f1,
        "precision": macro_pre,
        "recall":    macro_rec,
        "per_class_auc": dict(zip(CLASSES, aucs)),
    }
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    train_tf = get_transforms("train", args.img_size)
    val_tf   = get_transforms("val",   args.img_size)

    train_ds = ChestXray14Dataset(args.data_dir, split="train", transform=train_tf)
    val_ds   = ChestXray14Dataset(args.data_dir, split="val",   transform=val_tf)
    test_ds  = ChestXray14Dataset(args.data_dir, split="test",  transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # ── Model ────────────────────────────────────────────────────────────────
    model = get_model(args.model, num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)

    # ── Optimizer & Scheduler ────────────────────────────────────────────────
    # Separate LR for backbone vs. head (common for fine-tuning)
    head_params     = [p for n, p in model.named_parameters() if "head" in n or "classifier" in n]
    backbone_params = [p for n, p in model.named_parameters() if "head" not in n and "classifier" not in n]

    optimizer = AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], weight_decay=args.weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Loss: Binary Cross-Entropy (multi-label) ─────────────────────────────
    # pos_weight handles class imbalance (compute from training set)
    pos_weight = train_ds.get_pos_weight().to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_auc = 0.0
    history  = []

    print(f"\n{'='*60}")
    print(f"Training: {args.model.upper()} | Epochs: {args.epochs} | LR: {args.lr}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp,
                                     epoch=epoch, total_epochs=args.epochs)
        val_metrics = evaluate(model, val_loader, criterion, device, desc="    Val")

        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch [{epoch:02d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val AUC: {val_metrics['macro_auc']:.4f} | "
              f"Val F1: {val_metrics['macro_f1']:.4f} | "
              f"Time: {elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        # Save best model
        if val_metrics["macro_auc"] > best_auc:
            best_auc = val_metrics["macro_auc"]
            save_checkpoint(model, optimizer, epoch, val_metrics,
                            path=os.path.join(args.output_dir, f"{args.model}_best.pth"))
            print(f"  ✓ New best AUC: {best_auc:.4f} — checkpoint saved")

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Final Test Evaluation")
    print(f"{'='*60}")

    # Load best checkpoint
    ckpt = torch.load(os.path.join(args.output_dir, f"{args.model}_best.pth"), weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"Test Macro AUC:  {test_metrics['macro_auc']:.4f}")
    print(f"Test Macro F1:   {test_metrics['macro_f1']:.4f}")
    print(f"Test Precision:  {test_metrics['precision']:.4f}")
    print(f"Test Recall:     {test_metrics['recall']:.4f}")
    print("\nPer-Class AUC:")
    for cls, auc in test_metrics["per_class_auc"].items():
        print(f"  {cls:<22} {auc:.4f}")

    log_metrics(history, test_metrics, args, save_dir=args.output_dir)


if __name__ == "__main__":
    main()
