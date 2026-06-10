"""
dataset.py — NIH ChestX-ray14 Dataset loader
Expects the standard Kaggle directory layout:
    data/NIH_ChestXray14/
        images/          (all .png files)
        Data_Entry_2017.csv
        train_val_list.txt
        test_list.txt
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

CLASSES = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia"
]


def get_transforms(split: str, img_size: int = 224):
    """Return augmentation pipeline for train / val+test."""
    mean = [0.485, 0.456, 0.406]   # ImageNet stats
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return T.Compose([
            T.Resize((img_size + 32, img_size + 32)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])


class ChestXray14Dataset(Dataset):
    """
    Multi-label dataset for NIH ChestX-ray14.

    split: "train" | "val" | "test"
        - train/val are drawn from train_val_list.txt (80/20 split)
        - test comes from test_list.txt
    """

    def __init__(self, root: str, split: str = "train",
                 transform=None, val_fraction: float = 0.194):
        self.root      = root
        self.split     = split
        self.transform = transform

        # ── Load metadata ────────────────────────────────────────────────────
        csv_path = os.path.join(root, "Data_Entry_2017.csv")
        df = pd.read_csv(csv_path)
        df = df[["Image Index", "Finding Labels"]].copy()

        # Build binary label matrix
        for cls in CLASSES:
            df[cls] = df["Finding Labels"].apply(lambda x: int(cls in x.split("|")))

        # ── Split filenames ───────────────────────────────────────────────────
        tv_path   = os.path.join(root, "train_val_list.txt")
        test_path = os.path.join(root, "test_list.txt")

        with open(tv_path)   as f: tv_files   = set(f.read().splitlines())
        with open(test_path) as f: test_files  = set(f.read().splitlines())

        if split == "test":
            df = df[df["Image Index"].isin(test_files)].reset_index(drop=True)
        else:
            df = df[df["Image Index"].isin(tv_files)].reset_index(drop=True)
            # val_fraction=0.194 → val ≈15% of total, train ≈62% of total
            # (test is fixed at 22.8% by NIH; 70/15/15 is not achievable)
            np.random.seed(42)
            idx      = np.random.permutation(len(df))
            cut      = int(len(df) * (1 - val_fraction))
            train_idx, val_idx = idx[:cut], idx[cut:]
            if split == "train":
                df = df.iloc[train_idx].reset_index(drop=True)
            else:
                df = df.iloc[val_idx].reset_index(drop=True)

        self.df     = df
        self.labels = df[CLASSES].values.astype(np.float32)

        # ── Build filename → full path lookup (handles Kaggle's images_00X layout) ──
        self._img_map = self._build_image_map(root)
        print(f"[{split.upper():5s}] {len(df):,} images loaded | "
              f"{len(self._img_map):,} images indexed on disk")

    @staticmethod
    def _build_image_map(root: str) -> dict:
        """
        Walk all direct subdirectories of `root` named 'images*' (e.g. images_001)
        as well as a flat 'images/' folder, and return {filename: full_path}.
        """
        img_map = {}
        images_root = os.path.join(root, "images")
        if os.path.isdir(images_root):
            # Flat layout: all PNGs directly in images/
            for fname in os.listdir(images_root):
                if fname.lower().endswith(".png"):
                    img_map[fname] = os.path.join(images_root, fname)
        # Kaggle layout: images_001/ … images_012/
        for entry in sorted(os.listdir(root)):
            if entry.startswith("images_") and os.path.isdir(os.path.join(root, entry)):
                sub = os.path.join(root, entry, "images")
                scan_dir = sub if os.path.isdir(sub) else os.path.join(root, entry)
                for fname in os.listdir(scan_dir):
                    if fname.lower().endswith(".png"):
                        img_map[fname] = os.path.join(scan_dir, fname)
        return img_map

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        fname = self.df.iloc[idx]["Image Index"]
        img_path = self._img_map.get(fname)
        if img_path is None:
            raise FileNotFoundError(
                f"Image '{fname}' not found under '{self.root}'. "
                "Check that your images_00X folders are inside the data root."
            )
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label

    def get_pos_weight(self):
        """
        Compute pos_weight for BCEWithLogitsLoss to handle class imbalance.
        pos_weight[i] = (# negatives) / (# positives) for class i.
        """
        pos = self.labels.sum(axis=0)
        neg = len(self.labels) - pos
        weight = neg / (pos + 1e-6)
        return torch.tensor(weight, dtype=torch.float32)
