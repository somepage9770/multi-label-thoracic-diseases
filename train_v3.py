"""
train_v3.py — Multi-Label Thoracic Disease Classification — Round 3
CheXNet training recipe applied to modern architectures.

Key changes over train_v2.py:
  · BCE + pos_weight loss  (CheXNet used this — more stable than Focal at high LR)
  · LR head = 1e-3, backbone = 1e-4  (10x higher than Round 2)
  · ReduceLROnPlateau ×0.1 patience=5  (CheXNet drops LR when val_auc stalls)
  · 80 epochs  (more room for plateau scheduler to fire multiple times)
  · All Round 2 augmentations kept (CLAHE, RandomGamma, GaussianNoise, RandomAffine)
  · Two-layer head + dropout 0.4 kept
  · Gradient clipping kept (critical for Transformers at high LR)

Usage:
    python train_v3.py --model efficientnet
    python train_v3.py --model densenet
    python train_v3.py --model vit
    python train_v3.py --model swin

Checkpoints → outputs_v3/{model}_best.pth
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, LinearLR, SequentialLR
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from tqdm import tqdm
import torchvision.transforms as T

from dataset import ChestXray14Dataset
from models import get_model
from utils import save_checkpoint, AverageMeter, log_metrics

CLASSES = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia"
]
NUM_CLASSES = len(CLASSES)
THRESHOLD   = 0.50


# ── Radiological transforms (same as v2) ──────────────────────────────────────

class RandomGamma(object):
    def __init__(self, gamma_range=(0.8, 1.2)):
        self.lo, self.hi = gamma_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.lo + (self.hi - self.lo) * torch.rand(1).item()
        return x.clamp(0, 1).pow(gamma)


class GaussianNoise(object):
    def __init__(self, sigma_range=(0.0, 0.05)):
        self.lo, self.hi = sigma_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        sigma = self.lo + (self.hi - self.lo) * torch.rand(1).item()
        return (x + sigma * torch.randn_like(x)).clamp(0, 1)


def get_transforms_v3(split: str, img_size: int = 224):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if split == "train":
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=3),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            RandomGamma((0.8, 1.2)),
            GaussianNoise((0.0, 0.05)),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


# ── Head architecture (same as v2) ────────────────────────────────────────────

def _make_head(in_feat, hidden, p):
    return nn.Sequential(
        nn.Linear(in_feat, hidden),
        nn.ReLU(inplace=False),
        nn.Dropout(p=p),
        nn.Linear(hidden, NUM_CLASSES),
    )


def add_dropout(model, name, p=0.4):
    if name == "efficientnet":
        in_feat = model.classifier[1].in_features
        model.classifier = _make_head(in_feat, 512, p)
    elif name == "densenet":
        in_feat = model.classifier[1].in_features
        model.classifier = _make_head(in_feat, 512, p)
    elif name == "vit":
        in_feat = model.heads.head.in_features
        model.heads.head = _make_head(in_feat, 256, p)
    elif name == "swin":
        in_feat = model.head.in_features
        model.head = _make_head(in_feat, 256, p)
    return model


# ── CLAHE path remapping (same as v2) ─────────────────────────────────────────

def patch_clahe_map(ds, clahe_dir: str) -> None:
    if not os.path.isdir(clahe_dir):
        print(f"[WARN] clahe_dir not found: {clahe_dir}. Using original images.")
        return
    remapped = 0
    for fname in list(ds._img_map.keys()):
        clahe_path = os.path.join(clahe_dir, fname)
        if os.path.exists(clahe_path):
            ds._img_map[fname] = clahe_path
            remapped += 1
    print(f"  CLAHE remap: {remapped:,} / {len(ds._img_map):,} images → {clahe_dir}")


# ── Training / evaluation ─────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scaler,
                    use_amp=True, epoch=0, total_epochs=0):
    model.train()
    losses = AverageMeter()
    bar = tqdm(loader, desc=f"  Train [{epoch:02d}/{total_epochs}]",
               unit="batch", leave=False, dynamic_ncols=True)
    for imgs, labels in bar:
        imgs, labels = imgs.to(device), labels.to(device).float()
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
            loss   = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
        loss   = criterion(logits, labels)
        losses.update(loss.item(), imgs.size(0))
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        bar.set_postfix(loss=f"{losses.avg:.4f}")

    all_probs  = np.concatenate(all_probs,  axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    aucs = []
    for i in range(NUM_CLASSES):
        if all_labels[:, i].sum() > 0:
            aucs.append(roc_auc_score(all_labels[:, i], all_probs[:, i]))
    macro_auc = np.mean(aucs)

    preds        = (all_probs >= THRESHOLD).astype(int)
    macro_f1     = f1_score(all_labels, preds, average="macro",    zero_division=0)
    weighted_f1  = f1_score(all_labels, preds, average="weighted", zero_division=0)
    macro_pre    = precision_score(all_labels, preds, average="macro",    zero_division=0)
    macro_rec    = recall_score(all_labels,    preds, average="macro",    zero_division=0)

    return {
        "loss":          losses.avg,
        "macro_auc":     macro_auc,
        "macro_f1":      macro_f1,
        "weighted_f1":   weighted_f1,
        "precision":     macro_pre,
        "recall":        macro_rec,
        "per_class_auc": dict(zip(CLASSES, aucs)),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        type=str,   default="efficientnet",
                   choices=["efficientnet", "vit", "swin", "densenet"])
    p.add_argument("--data_dir",     type=str,   default="./data")
    p.add_argument("--output_dir",   type=str,   default="./outputs_v3")
    p.add_argument("--epochs",       type=int,   default=80)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--img_size",     type=int,   default=224)
    p.add_argument("--num_workers",  type=int,   default=2)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--dropout",      type=float, default=0.4)
    p.add_argument("--lr_patience",   type=int,   default=5,
                   help="ReduceLROnPlateau patience before dropping LR x0.5")
    p.add_argument("--es_patience",   type=int,   default=20,
                   help="Early stopping patience (epochs without val AUC improvement)")
    p.add_argument("--warmup_epochs", type=int,   default=5,
                   help="Linear warmup epochs before plateau scheduler takes over")
    p.add_argument("--max_pos_weight", type=float, default=10.0,
                   help="Cap pos_weight to avoid gradient explosion from rare classes")
    p.add_argument("--clahe_dir",    type=str,   default="./data/images_clahe")
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    train_tf = get_transforms_v3("train", args.img_size)
    val_tf   = get_transforms_v3("val",   args.img_size)

    train_ds = ChestXray14Dataset(args.data_dir, split="train", transform=train_tf)
    val_ds   = ChestXray14Dataset(args.data_dir, split="val",   transform=val_tf)
    test_ds  = ChestXray14Dataset(args.data_dir, split="test",  transform=val_tf)

    for ds in (train_ds, val_ds, test_ds):
        patch_clahe_map(ds, args.clahe_dir)

    pw = args.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=pw, prefetch_factor=2 if pw else None)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=pw, prefetch_factor=2 if pw else None)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=pw, prefetch_factor=2 if pw else None)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = get_model(args.model, num_classes=NUM_CLASSES, pretrained=True)
    model = add_dropout(model, args.model, p=args.dropout)
    model = model.to(device)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    head_params     = [p for n, p in model.named_parameters()
                       if "head" in n or "classifier" in n]
    backbone_params = [p for n, p in model.named_parameters()
                       if "head" not in n and "classifier" not in n]

    optimizer = AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},   # backbone: lr/10
        {"params": head_params,     "lr": args.lr},          # head: lr
    ], weight_decay=args.weight_decay)

    # Warmup 5 épocas → luego plateau ×0.1 cuando val AUC se estanque
    warmup  = LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                       total_iters=args.warmup_epochs)
    plateau = ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                patience=args.lr_patience, min_lr=1e-7)

    # ── Loss: BCE + pos_weight capado (evita gradientes ×500 de Hernia) ───────
    pos_weight = train_ds.get_pos_weight().to(device)
    pos_weight = pos_weight.clamp(max=args.max_pos_weight)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_auc      = 0.0
    epochs_no_imp = 0
    history       = []
    ckpt_path     = os.path.join(args.output_dir, f"{args.model}_best.pth")

    print(f"\n{'='*60}")
    print(f"Training v3 (CheXNet recipe): {args.model.upper()} | "
          f"Epochs: {args.epochs} | LR head: {args.lr} | backbone: {args.lr*0.1}")
    print(f"Loss: BCE + pos_weight (cap={args.max_pos_weight}) | Dropout: {args.dropout}")
    print(f"Augmentation: CLAHE + RandomGamma + GaussianNoise + RandomAffine")
    print(f"Scheduler: Warmup({args.warmup_epochs} ep) → Plateau ×0.5 (patience={args.lr_patience})")
    print(f"Early stopping patience: {args.es_patience} epochs")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss  = train_one_epoch(model, train_loader, optimizer, criterion,
                                      device, scaler, use_amp,
                                      epoch=epoch, total_epochs=args.epochs)
        val_metrics = evaluate(model, val_loader, criterion, device, desc="    Val")

        # Warmup primeras N épocas, luego plateau monitorea val AUC
        if epoch <= args.warmup_epochs:
            warmup.step()
        else:
            plateau.step(val_metrics["macro_auc"])
        current_lr = optimizer.param_groups[-1]["lr"]
        elapsed = time.time() - t0

        print(f"Epoch [{epoch:02d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val AUC: {val_metrics['macro_auc']:.4f} | "
              f"Val F1: {val_metrics['macro_f1']:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["macro_auc"] > best_auc:
            best_auc = val_metrics["macro_auc"]
            epochs_no_imp = 0
            save_checkpoint(model, optimizer, epoch, val_metrics, path=ckpt_path)
            print(f"  ✓ New best AUC: {best_auc:.4f} — checkpoint saved")
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= args.es_patience:
                print(f"\n  ⏹ Early stopping: no improvement for {args.es_patience} epochs.")
                break

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Final Test Evaluation (v3) — {args.model.upper()}")
    print(f"{'='*60}")

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"Test Macro AUC:    {test_metrics['macro_auc']:.4f}")
    print(f"Test F1 macro:     {test_metrics['macro_f1']:.4f}")
    print(f"Test F1 weighted:  {test_metrics['weighted_f1']:.4f}")
    print(f"Test Precision:    {test_metrics['precision']:.4f}")
    print(f"Test Recall:       {test_metrics['recall']:.4f}")
    print("\nPer-Class AUC:")
    for cls, auc in test_metrics["per_class_auc"].items():
        print(f"  {cls:<22} {auc:.4f}")

    log_metrics(history, test_metrics, args, save_dir=args.output_dir)


if __name__ == "__main__":
    main()
