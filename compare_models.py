"""
compare_models.py — Run all three models sequentially and produce
the comparison table + figures needed for the IEEE paper.

Usage:
    python compare_models.py --data_dir ./data/NIH_ChestXray14 --epochs 30
"""

import os
import json
import argparse
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

MODELS = ["efficientnet", "vit", "swin"]
MODEL_LABELS = {
    "efficientnet": "EfficientNetV2-S",
    "vit":          "ViT-B/16",
    "swin":         "Swin-T",
}

# Approximate parameter counts (millions) — fill from models.py output
PARAMS = {
    "efficientnet": 21.5,
    "vit":          86.6,
    "swin":         28.3,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   default="./data/NIH_ChestXray14")
    p.add_argument("--epochs",     type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_dir", default="./outputs")
    return p.parse_args()


def run_training(model_name: str, args):
    """Launch train.py as a subprocess for each model."""
    cmd = [
        "python", "train.py",
        "--model",      model_name,
        "--data_dir",   args.data_dir,
        "--epochs",     str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--output_dir", args.output_dir,
    ]
    print(f"\n{'='*60}")
    print(f"  Starting {MODEL_LABELS[model_name]}")
    print(f"{'='*60}")
    subprocess.run(cmd, check=True)


def load_results(output_dir: str) -> pd.DataFrame:
    """Read all *_results.json and merge into one DataFrame."""
    rows = []
    for model_name in MODELS:
        path = os.path.join(output_dir, f"{model_name}_results.json")
        if not os.path.exists(path):
            print(f"  [WARN] {path} not found — skipping")
            continue
        with open(path) as f:
            data = json.load(f)
        test = data["test"]
        rows.append({
            "Model":      MODEL_LABELS[model_name],
            "Params (M)": PARAMS[model_name],
            "AUC-ROC":    round(test["macro_auc"], 4),
            "F1-Score":   round(test["macro_f1"],  4),
            "Precision":  round(test["precision"],  4),
            "Recall":     round(test["recall"],     4),
        })
    return pd.DataFrame(rows)


def plot_comparison(df: pd.DataFrame, save_dir: str):
    """Bar charts for the four main metrics — ready for the paper."""
    metrics = ["AUC-ROC", "F1-Score", "Precision", "Recall"]
    colors  = ["#2196F3", "#FF5722", "#4CAF50"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4))
    for ax, metric in zip(axes, metrics):
        bars = ax.bar(df["Model"], df[metric], color=colors[:len(df)], width=0.5)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.suptitle("Model Comparison — NIH ChestX-ray14", fontsize=14, y=1.02)
    plt.tight_layout()
    out = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison chart saved → {out}")


def plot_per_class_auc(output_dir: str):
    """Heatmap of per-class AUC for each model — good for the paper."""
    import numpy as np
    import json

    CLASSES = [
        "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
        "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
        "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia"
    ]

    matrix = []
    labels = []
    for model_name in MODELS:
        path = os.path.join(output_dir, f"{model_name}_results.json")
        if not os.path.exists(path): continue
        with open(path) as f: data = json.load(f)
        auc_dict = data["test"]["per_class_auc"]
        row = [auc_dict.get(c, 0) for c in CLASSES]
        matrix.append(row)
        labels.append(MODEL_LABELS[model_name])

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, vmin=0.5, vmax=1.0, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)));  ax.set_yticklabels(labels, fontsize=11)
    for i in range(len(labels)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="AUC-ROC")
    ax.set_title("Per-Class AUC-ROC by Model", fontsize=13)
    plt.tight_layout()
    out = os.path.join(output_dir, "per_class_auc_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Per-class heatmap saved → {out}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Train all models
    for model_name in MODELS:
        run_training(model_name, args)

    # Aggregate results
    df = load_results(args.output_dir)
    print("\n" + "="*60)
    print("FINAL COMPARISON TABLE")
    print("="*60)
    print(df.to_string(index=False))

    # Save table as CSV and LaTeX for the paper
    df.to_csv(os.path.join(args.output_dir, "final_comparison.csv"), index=False)
    latex = df.to_latex(index=False, float_format="%.4f",
                        caption="Model comparison on NIH ChestX-ray14 test set.",
                        label="tab:results")
    with open(os.path.join(args.output_dir, "table_results.tex"), "w") as f:
        f.write(latex)
    print(f"\nLaTeX table saved → {args.output_dir}/table_results.tex")

    # Figures
    plot_comparison(df, args.output_dir)
    plot_per_class_auc(args.output_dir)


if __name__ == "__main__":
    main()
