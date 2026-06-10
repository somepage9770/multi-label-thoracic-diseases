"""
train_v2.py — Multi-Label Thoracic Disease Classification — Round 2
Improvements over train.py:
  · 60 epochs              (was 30)
  · Focal Loss             (was BCEWithLogitsLoss)
  · Threshold 0.60         (was 0.85)
  · CLAHE pre-computed offline via preprocess_clahe.py (no per-epoch overhead)
  · Random Gamma + Gaussian Noise augmentation (train only)
  · RandomAffine           (train only)
  · Higher dropout (0.4) in all model heads
  · DenseNet-121 supported via --model densenet

Usage:
    # 1. Run CLAHE preprocessing once (only needed the first time):
    python preprocess_clahe.py

    # 2. Train each model:
    python train_v2.py --model efficientnet
    python train_v2.py --model densenet
    python train_v2.py --model vit
    python train_v2.py --model swin

Checkpoints → outputs_v2/{model}_best.pth   (does NOT overwrite v1 outputs/)
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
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
THRESHOLD   = 0.60


# ── Radiological custom transforms ────────────────────────────────────────────
# CLAHE is applied offline via preprocess_clahe.py — not here.

class RandomGamma(object):
    """
    Random gamma correction on tensor [C,H,W] in [0,1].
    Tensor ops are much faster than PIL→numpy→PIL conversion.
    """
    def __init__(self, gamma_range: tuple = (0.7, 1.5), p: float = 0.5):
        self.gamma_range = gamma_range
        self.p           = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        gamma = self.gamma_range[0] + torch.rand(1).item() * (self.gamma_range[1] - self.gamma_range[0])
        return tensor.clamp(1e-8, 1.0).pow(gamma)


class GaussianNoise(object):
    """
    Additive Gaussian noise on tensor [C,H,W] in [0,1].
    Simulates quantum noise from X-ray detectors.
    """
    def __init__(self, std_range: tuple = (0.01, 0.04), p: float = 0.5):
        self.std_range = std_range
        self.p         = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        std = self.std_range[0] + torch.rand(1).item() * (self.std_range[1] - self.std_range[0])
        return (tensor + torch.randn_like(tensor) * std).clamp(0.0, 1.0)


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_transforms_v2(split: str, img_size: int = 224):
    """
    v2 pipeline. CLAHE is already baked into images by preprocess_clahe.py.
    Gamma + Noise are random and only active during training.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return T.Compose([
            T.Resize((img_size + 32, img_size + 32)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(),
            T.RandomRotation(degrees=15),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=5),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            T.ToTensor(),
            RandomGamma(gamma_range=(0.7, 1.5), p=0.5),    # tensor op — fast
            GaussianNoise(std_range=(0.01, 0.04), p=0.5),  # tensor op — fast
            T.Normalize(mean, std),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])


# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary Focal Loss for multi-label classification.
    Focuses training on hard, mis-classified examples and down-weights easy negatives.
    alpha=0.25, gamma=2.0 are the values from the original RetinaNet paper (Lin et al. 2017).
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 pos_weight: torch.Tensor = None):
        super().__init__()
        self.alpha      = alpha
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce     = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs   = torch.sigmoid(logits)
        pt      = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(targets, self.alpha),
            torch.full_like(targets, 1 - self.alpha),
        )
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()


# ── Improved classification heads ─────────────────────────────────────────────

def _make_head(in_feat: int, hidden: int, p: float) -> nn.Sequential:
    """
    Two-layer head: Linear → ReLU → Dropout → Linear.
    Improvement over CheXNet (direct Linear only) and v2-flat (Dropout + Linear):
    the hidden layer lets the model learn non-linear disease combinations
    from backbone features before the final prediction.
    """
    return nn.Sequential(
        nn.Linear(in_feat, hidden),
        nn.ReLU(inplace=False),
        nn.Dropout(p=p),
        nn.Linear(hidden, NUM_CLASSES),
    )


def add_dropout(model: nn.Module, name: str, p: float = 0.4) -> nn.Module:
    """
    Replace each model's head with a two-layer improved head.
    Hidden sizes chosen as ~half the backbone output dimension.
      EfficientNetV2-S : 1280 → 512 → 14
      DenseNet-121     : 1024 → 512 → 14   (CheXNet was just 1024 → 14)
      ViT-B/16         :  768 → 256 → 14
      Swin-T           :  768 → 256 → 14
    """
    if name == "efficientnet":
        in_feat = model.classifier[1].in_features          # 1280
        model.classifier = _make_head(in_feat, 512, p)
    elif name == "densenet":
        in_feat = model.classifier[1].in_features          # 1024
        model.classifier = _make_head(in_feat, 512, p)
    elif name == "vit":
        in_feat = model.heads.head.in_features             # 768
        model.heads.head = _make_head(in_feat, 256, p)
    elif name == "swin":
        in_feat = model.head.in_features                   # 768
        model.head = _make_head(in_feat, 256, p)
    return model


# ── Training / evaluation ─────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scaler,
                    use_amp=True, epoch=0, total_epochs=0, label_smooth=0.0):
    model.train()
    losses = AverageMeter()
    bar = tqdm(loader, desc=f"  Train [{epoch:02d}/{total_epochs}]",
               unit="batch", leave=False, dynamic_ncols=True)
    skipped = 0
    for imgs, labels in bar:
        try:
            imgs, labels = imgs.to(device), labels.to(device).float()
            if label_smooth > 0:
                labels = labels * (1 - label_smooth) + 0.5 * label_smooth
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
            bar.set_postfix(loss=f"{losses.avg:.4f}", skip=skipped)
        except Exception as e:
            skipped += 1
            optimizer.zero_grad()
            torch.cuda.empty_cache()
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            if skipped <= 3:
                print(f"\n  [WARN] Batch skipped (epoch {epoch}, skip #{skipped}): {str(e)[:80]}")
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
    p.add_argument("--output_dir",   type=str,   default="./outputs_v2")
    p.add_argument("--epochs",       type=int,   default=60)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--img_size",     type=int,   default=224)
    p.add_argument("--num_workers",  type=int,   default=2)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--dropout",      type=float, default=0.4)
    p.add_argument("--focal_alpha",  type=float, default=0.25)
    p.add_argument("--focal_gamma",  type=float, default=2.0)
    p.add_argument("--clahe_dir",    type=str,   default="./data/images_clahe",
                   help="Folder with pre-computed CLAHE images (run preprocess_clahe.py first)")
    p.add_argument("--label_smooth",  type=float, default=0.0,
                   help="Label smoothing epsilon for noisy NIH labels (0 = disabled)")
    return p.parse_args()


def make_balanced_sampler(dataset) -> WeightedRandomSampler:
    """
    Assign each training sample a weight proportional to the sum of
    inverse class frequencies for its positive labels.
    Rare diseases (Hernia, Emphysema, …) get upsampled automatically.
    """
    labels = dataset.labels                          # (N, 14) float32
    class_freq   = labels.sum(axis=0) / len(labels)  # (14,) prevalence
    class_weight = 1.0 / (class_freq + 1e-6)         # inverse freq
    # sample weight = sum of weights of its positive classes (0-label = 0 contribution)
    sample_weights = (labels * class_weight).sum(axis=1)
    sample_weights = sample_weights / sample_weights.sum()  # normalise
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(dataset),
        replacement=True,
    )


def patch_clahe_map(ds, clahe_dir: str) -> None:
    """Replace dataset image paths with pre-computed CLAHE versions if available."""
    if not os.path.isdir(clahe_dir):
        print(f"[WARN] clahe_dir not found: {clahe_dir}. Using original images.")
        print("       Run: python preprocess_clahe.py")
        return
    remapped = 0
    for fname in list(ds._img_map.keys()):
        clahe_path = os.path.join(clahe_dir, fname)
        if os.path.exists(clahe_path):
            ds._img_map[fname] = clahe_path
            remapped += 1
    print(f"  CLAHE remap: {remapped:,} / {len(ds._img_map):,} images → {clahe_dir}")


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
    train_tf = get_transforms_v2("train", args.img_size)
    val_tf   = get_transforms_v2("val",   args.img_size)

    train_ds = ChestXray14Dataset(args.data_dir, split="train", transform=train_tf)
    val_ds   = ChestXray14Dataset(args.data_dir, split="val",   transform=val_tf)
    test_ds  = ChestXray14Dataset(args.data_dir, split="test",  transform=val_tf)

    # Point all splits to CLAHE pre-processed images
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

    # ── Optimizer & Scheduler ─────────────────────────────────────────────────
    head_params     = [p for n, p in model.named_parameters()
                       if "head" in n or "classifier" in n]
    backbone_params = [p for n, p in model.named_parameters()
                       if "head" not in n and "classifier" not in n]

    optimizer = AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], weight_decay=args.weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Loss ──────────────────────────────────────────────────────────────────
    pos_weight = train_ds.get_pos_weight().to(device)
    criterion  = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma,
                           pos_weight=pos_weight)

    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_auc  = 0.0
    history   = []
    ckpt_path = os.path.join(args.output_dir, f"{args.model}_best.pth")

    print(f"\n{'='*60}")
    print(f"Training v2: {args.model.upper()} | Epochs: {args.epochs} | "
          f"LR: {args.lr} | Threshold: {THRESHOLD}")
    print(f"FocalLoss α={args.focal_alpha} γ={args.focal_gamma} | Dropout: {args.dropout}")
    print(f"Augmentation: CLAHE + RandomGamma + GaussianNoise + RandomAffine")
    print(f"LR scheduler: CosineAnnealingLR")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss  = train_one_epoch(model, train_loader, optimizer, criterion,
                                      device, scaler, use_amp,
                                      epoch=epoch, total_epochs=args.epochs,
                                      label_smooth=args.label_smooth)
        val_metrics = evaluate(model, val_loader, criterion, device, desc="    Val")
        scheduler.step()
        current_lr = optimizer.param_groups[-1]["lr"]  # head LR
        elapsed = time.time() - t0

        print(f"Epoch [{epoch:02d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val AUC: {val_metrics['macro_auc']:.4f} | "
              f"Val F1 macro: {val_metrics['macro_f1']:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["macro_auc"] > best_auc:
            best_auc = val_metrics["macro_auc"]
            save_checkpoint(model, optimizer, epoch, val_metrics, path=ckpt_path)
            print(f"  ✓ New best AUC: {best_auc:.4f} — checkpoint saved")

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Final Test Evaluation (v2) — {args.model.upper()}")
    print(f"{'='*60}")

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"Test Macro AUC:       {test_metrics['macro_auc']:.4f}")
    print(f"Test F1 macro:        {test_metrics['macro_f1']:.4f}")
    print(f"Test F1 weighted:     {test_metrics['weighted_f1']:.4f}")
    print(f"Test Precision:       {test_metrics['precision']:.4f}")
    print(f"Test Recall:          {test_metrics['recall']:.4f}")
    print("\nPer-Class AUC:")
    for cls, auc in test_metrics["per_class_auc"].items():
        print(f"  {cls:<22} {auc:.4f}")

    log_metrics(history, test_metrics, args, save_dir=args.output_dir)


if __name__ == "__main__":
    main()
