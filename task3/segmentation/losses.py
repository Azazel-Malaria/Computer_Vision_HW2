from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(self, num_classes: int = 3, smooth: float = 1.0, include_background: bool = True) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dims)
        cardinality = torch.sum(probs + one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        if not self.include_background and dice.numel() > 1:
            dice = dice[1:]
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):

    def __init__(self, num_classes: int = 3, ce_weight: float = 1.0, dice_weight: float = 1.0, class_weights=None) -> None:
        super().__init__()
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.ce = nn.CrossEntropyLoss(weight=weight_tensor)
        self.dice = DiceLoss(num_classes=num_classes)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.ce.weight is not None and self.ce.weight.device != logits.device:
            self.ce.weight = self.ce.weight.to(logits.device)
        return self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)


def build_loss(name: str, num_classes: int = 3, class_weights=None, ce_weight: float = 1.0, dice_weight: float = 1.0) -> nn.Module:
    name = name.lower()
    if name == "ce":
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        return nn.CrossEntropyLoss(weight=weight_tensor)
    if name == "dice":
        return DiceLoss(num_classes=num_classes)
    if name in {"ce_dice", "combined", "combo"}:
        return CombinedLoss(num_classes=num_classes, ce_weight=ce_weight, dice_weight=dice_weight, class_weights=class_weights)
    raise ValueError(f"Unknown loss: {name}. Use one of: ce, dice, ce_dice.")
