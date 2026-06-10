"""
preprocess_clahe.py — Apply CLAHE to all NIH ChestX-ray14 images once.
Saves results to data/images_clahe/ so train_v2.py loads pre-processed images
instead of running CLAHE on the fly every epoch.

Usage:
    python preprocess_clahe.py
    python preprocess_clahe.py --data_dir ./data --out_dir ./data/images_clahe
"""

import os
import argparse
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

from dataset import ChestXray14Dataset


def apply_clahe(img_path: str, out_path: str, clahe) -> None:
    img_np = np.array(Image.open(img_path).convert("RGB"))
    lab    = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    Image.fromarray(img_np).save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir",  type=str, default="./data/images_clahe")
    parser.add_argument("--clip",     type=float, default=2.0)
    parser.add_argument("--tile",     type=int,   default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Reuse dataset's image map — finds all PNGs across images/ and images_00X/ folders
    img_map = ChestXray14Dataset._build_image_map(args.data_dir)
    print(f"Found {len(img_map):,} images to process → {args.out_dir}")

    clahe = cv2.createCLAHE(clipLimit=args.clip,
                             tileGridSize=(args.tile, args.tile))

    skipped = 0
    for fname, src_path in tqdm(img_map.items(), unit="img", dynamic_ncols=True):
        out_path = os.path.join(args.out_dir, fname)
        if os.path.exists(out_path):
            skipped += 1
            continue
        apply_clahe(src_path, out_path, clahe)

    print(f"\nDone. {len(img_map) - skipped:,} processed, {skipped:,} already existed.")
    print(f"Images saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
