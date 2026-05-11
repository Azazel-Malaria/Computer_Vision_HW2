from __future__ import annotations

import torch.nn as nn

try:
    import timm
except ImportError as exc:  # pragma: no cover
    timm = None
    _IMPORT_ERROR = exc


TIMM_ARCH_MAP = {
    "vit_tiny": "vit_tiny_patch16_224",
    "swin_t": "swin_tiny_patch4_window7_224",
}


def build_timm_classifier(arch: str, num_classes: int = 37, pretrained: bool = True) -> nn.Module:
    if timm is None:  # pragma: no cover
        raise ImportError("Please install timm: pip install timm") from _IMPORT_ERROR
    if arch not in TIMM_ARCH_MAP:
        raise ValueError(f"Unsupported timm arch: {arch}. Available: {list(TIMM_ARCH_MAP)}")
    return timm.create_model(TIMM_ARCH_MAP[arch], pretrained=pretrained, num_classes=num_classes)
