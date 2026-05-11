from __future__ import annotations

from typing import Literal
from collections import OrderedDict

import torch.nn as nn
from torchvision import models

from .attention import CBAM, SEBlock


AttentionType = Literal["none", "se", "cbam"]


def _get_resnet_constructor(arch: str):
    if arch == "resnet18":
        return models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1
    if arch == "resnet34":
        return models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1
    raise ValueError(f"Unsupported ResNet arch: {arch}")


def _attention(channels: int, attention: AttentionType) -> nn.Module:
    if attention == "se":
        return SEBlock(channels)
    if attention == "cbam":
        return CBAM(channels)
    if attention == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported attention type: {attention}")


def _insert_attention_after_basic_blocks(model: nn.Module, attention: AttentionType) -> nn.Module:
    if attention == "none":
        return model
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, layer_name)
        for idx, block in enumerate(layer):
            # BasicBlock.conv2.out_channels is the output channel size of the residual block.
            channels = block.conv2.out_channels
            attn_name = "se" if attention == "se" else "cbam"
            layer[idx] = nn.Sequential(OrderedDict([("block", block), (attn_name, _attention(channels, attention))]))
    return model


def build_resnet(
    arch: str = "resnet18",
    num_classes: int = 37,
    pretrained: bool = True,
    attention: AttentionType = "none",
) -> nn.Module:
    constructor, weights_cls = _get_resnet_constructor(arch)
    weights = weights_cls if pretrained else None
    model = constructor(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = _insert_attention_after_basic_blocks(model, attention)
    return model
