"""
benchmark.py — Measures inference time, GPU memory, training time per batch,
and checkpoint size for all four Experiment III models.

Usage:
    python benchmark.py
"""

import os
import time
import json
import torch
import torch.nn as nn
import numpy as np

from models import get_model
from train_v3 import add_dropout

MODELS        = ["efficientnet", "densenet", "swin", "vit"]
CHECKPOINT_DIR = "./outputs_v3"
IMG_SIZE       = 224
NUM_CLASSES    = 14
WARMUP_RUNS    = 30
MEASURE_RUNS   = 100


def get_checkpoint_mb(model_name):
    path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
    if not os.path.exists(path):
        return None
    return os.path.getsize(path) / (1024 ** 2)


def benchmark_model(model_name, device):
    model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    model = add_dropout(model, model_name, p=0.4)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] checkpoint not found: {ckpt_path}")
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    dummy_single = torch.randn(1,  3, IMG_SIZE, IMG_SIZE, device=device)
    dummy_batch  = torch.randn(32, 3, IMG_SIZE, IMG_SIZE, device=device)

    # ── Inference time (batch=1) ──────────────────────────────────────────────
    if device.type == "cuda":
        torch.cuda.synchronize()
    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model(dummy_single)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(MEASURE_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy_single)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    infer_ms = float(np.mean(times))

    # ── GPU memory during inference (batch=32) ────────────────────────────────
    peak_mem_mb = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = model(dummy_batch)
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # ── Training time per batch (forward + backward, batch=32) ───────────────
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    dummy_labels = torch.zeros(32, NUM_CLASSES, device=device)

    # warmup
    for _ in range(5):
        optimizer.zero_grad()
        out  = model(dummy_batch)
        loss = criterion(out, dummy_labels)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()

    train_times = []
    for _ in range(20):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad()
        out  = model(dummy_batch)
        loss = criterion(out, dummy_labels)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_times.append((time.perf_counter() - t0) * 1000)

    train_ms_per_batch = float(np.mean(train_times))

    # Estimate minutes per epoch (train set = 69,738 images, batch=32 → ~2180 batches)
    batches_per_epoch = 69738 // 32
    train_min_per_epoch = (train_ms_per_batch * batches_per_epoch) / (1000 * 60)

    return {
        "infer_ms_per_image": round(infer_ms, 2),
        "peak_mem_mb_batch32": round(peak_mem_mb, 1) if peak_mem_mb else None,
        "train_ms_per_batch":  round(train_ms_per_batch, 1),
        "train_min_per_epoch": round(train_min_per_epoch, 1),
        "checkpoint_mb":       round(get_checkpoint_mb(model_name), 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    results = {}
    for name in MODELS:
        print(f"Benchmarking {name}...")
        r = benchmark_model(name, device)
        if r:
            results[name] = r
            print(f"  Inference:  {r['infer_ms_per_image']:.2f} ms/img")
            print(f"  GPU memory: {r['peak_mem_mb_batch32']} MB  (batch=32)")
            print(f"  Train:      {r['train_ms_per_batch']:.1f} ms/batch  "
                  f"→ ~{r['train_min_per_epoch']:.1f} min/epoch")
            print(f"  Checkpoint: {r['checkpoint_mb']} MB")

    out_path = "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")

    print("\n── Summary table ─────────────────────────────────────────────")
    print(f"{'Model':<18} {'Infer(ms)':>10} {'GPU(MB)':>9} "
          f"{'Train(min/ep)':>14} {'Ckpt(MB)':>9}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<18} {r['infer_ms_per_image']:>10.2f} "
              f"{str(r['peak_mem_mb_batch32']):>9} "
              f"{r['train_min_per_epoch']:>14.1f} "
              f"{r['checkpoint_mb']:>9.1f}")


if __name__ == "__main__":
    main()
