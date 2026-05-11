from __future__ import annotations

import torch.nn as nn

from .resnet_attn import build_resnet
from .timm_models import build_timm_classifier


def build_model(arch: str, num_classes: int = 37, pretrained: bool = True, attention: str = "none") -> nn.Module:
    arch = arch.lower()
    attention = attention.lower()
    if arch in {"resnet18", "resnet34"}:
        return build_resnet(arch=arch, num_classes=num_classes, pretrained=pretrained, attention=attention)
    if arch in {"vit_tiny", "swin_t"}:
        if attention != "none":
            raise ValueError("SE/CBAM attention is implemented for ResNet baseline variants only.")
        return build_timm_classifier(arch=arch, num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown arch={arch}. Use resnet18/resnet34/vit_tiny/swin_t.")
