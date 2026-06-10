# Multi-Label Thoracic Disease Detection: A Deep Learning Architecture Comparison

**Author:** Max Georges Sainte Guzmán — Universidad Panamericana (0253961@up.edu.mx)

Comparative study of EfficientNetV2-S, ViT-B/16, Swin-T, and DenseNet-121 for multi-label classification of 14 thoracic diseases on the NIH ChestX-ray14 dataset.

**Best result:** EfficientNetV2-S — macro AUC-ROC **0.8066** (Experiment III)

---

## Dataset

Download NIH ChestX-ray14 from the [official NIH page](https://nihcc.app.box.com/v/ChestXray-NIHCC) and organize as follows:

```
data/
├── images/          # all 112,120 .png images
├── Data_Entry_2017.csv
├── train_val_list.txt
└── test_list.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ and a CUDA-capable GPU (recommended).

---

## Training

Three progressive experiments were evaluated:

### Experiment I — Baseline (BCE, 30 epochs)
```bash
python train.py --model efficientnet --output_dir ./outputs
python train.py --model vit          --output_dir ./outputs
python train.py --model swin         --output_dir ./outputs
python train.py --model densenet     --output_dir ./outputs
```

### Experiment II — Enhanced (Focal Loss + CLAHE, 60 epochs)
```bash
# Step 1: preprocess images with CLAHE
python preprocess_clahe.py --data_dir ./data --output_dir ./data_clahe

# Step 2: train all models
python train_v2.py --model efficientnet --data_dir ./data_clahe --output_dir ./outputs_v2
python train_v2.py --model vit          --data_dir ./data_clahe --output_dir ./outputs_v2
python train_v2.py --model swin         --data_dir ./data_clahe --output_dir ./outputs_v2
python train_v2.py --model densenet     --data_dir ./data_clahe --output_dir ./outputs_v2
```

### Experiment III — CheXNet-Inspired (BCE + warmup + plateau + early stopping)
```bash
python train_v3.py --model efficientnet --output_dir ./outputs_v3
python train_v3.py --model vit          --output_dir ./outputs_v3
python train_v3.py --model swin         --output_dir ./outputs_v3
python train_v3.py --model densenet     --output_dir ./outputs_v3
```

---

## Evaluation

```bash
python eval_model.py --model efficientnet --checkpoint ./outputs_v3/efficientnet_best.pth
```

---

## Grad-CAM Visualizations

```bash
# Best samples per model (Experiment III)
python gradcam_v3.py --model efficientnet --num_samples 5
python gradcam_v3.py --all --num_samples 5

# Same image across all 4 architectures (cross-architecture comparison)
python gradcam_compare.py --image 00026412_037.png
```

---

## Computational Benchmark

```bash
python benchmark.py
```

---

## Results Summary

| Model | Exp I AUC | Exp II AUC | Exp III AUC | Params | Infer. (ms) |
|---|---|---|---|---|---|
| EfficientNetV2-S | 0.7912 | 0.7931 | **0.8066** | 21.5M | 11.3 |
| Swin-T | 0.7950 | 0.7950 | 0.8016 | 27.5M | 8.8 |
| DenseNet-121 | 0.7894 | 0.7885 | 0.8004 | 7.0M | 14.0 |
| ViT-B/16 | 0.7793 | 0.7816 | 0.7763 | 86.6M | 7.5 |

---

## Repository Structure

```
├── train.py              # Experiment I training
├── train_v2.py           # Experiment II training
├── train_v3.py           # Experiment III training
├── models.py             # Model factory (all 4 architectures)
├── dataset.py            # ChestXray14 dataset loader
├── utils.py              # Metrics, checkpointing, logging
├── preprocess_clahe.py   # CLAHE preprocessing for Experiment II
├── eval_model.py         # Standalone evaluation script
├── gradcam_v3.py         # Grad-CAM for Experiment III models
├── gradcam_compare.py    # Cross-architecture Grad-CAM on same image
├── benchmark.py          # Computational cost benchmark
├── figures/              # Generated Grad-CAM images
├── outputs_v3/           # Experiment III results (JSON)
├── paper.tex             # IEEE conference paper (LaTeX source)
├── paper_overleaf.zip    # Ready-to-upload Overleaf package
└── requirements.txt
```
