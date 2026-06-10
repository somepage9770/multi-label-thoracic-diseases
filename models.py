"""
models.py — Model factory
Loads EfficientNetV2-S, ViT-B/16, Swin-T, and DenseNet-121 with pretrained
ImageNet weights, replaces the classification head for 14-class multi-label output.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


def get_model(name: str, num_classes: int = 14, pretrained: bool = True) -> nn.Module:
    """
    Args:
        name: one of 'efficientnet' | 'vit' | 'swin' | 'densenet'
        num_classes: output neurons (14 for ChestX-ray14)
        pretrained: load ImageNet weights

    Returns:
        nn.Module ready for fine-tuning
    """
    weights_arg = "DEFAULT" if pretrained else None

    if name == "efficientnet":
        model = tvm.efficientnet_v2_s(weights=weights_arg)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        model._model_name = "EfficientNetV2-S"

    elif name == "vit":
        model = tvm.vit_b_16(weights=weights_arg)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        model._model_name = "ViT-B/16"

    elif name == "swin":
        model = tvm.swin_t(weights=weights_arg)
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        model._model_name = "Swin-T"

    elif name == "densenet":
        model = tvm.densenet121(weights=weights_arg)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        model._model_name = "DenseNet-121"

    else:
        raise ValueError(f"Unknown model: {name}. Choose from efficientnet | vit | swin | densenet")

    # Count parameters
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model._model_name} | "
          f"Total params: {total/1e6:.1f}M | "
          f"Trainable: {trainable/1e6:.1f}M")

    return model


def count_parameters(model: nn.Module) -> dict:
    """Return parameter statistics for the paper's comparison table."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_M": total / 1e6, "trainable_M": trainable / 1e6}


if __name__ == "__main__":
    # Quick sanity check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy  = torch.randn(2, 3, 224, 224).to(device)

    for name in ["efficientnet", "vit", "swin", "densenet"]:
        m = get_model(name, num_classes=14, pretrained=False).to(device)
        out = m(dummy)
        print(f"  {name} output shape: {out.shape}")   # should be (2, 14)
