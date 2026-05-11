from __future__ import annotations

import torch


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Fast confusion matrix. Rows are ground truth, columns are predictions."""
    pred = pred.view(-1).long()
    target = target.view(-1).long()
    mask = (target >= 0) & (target < num_classes)
    idx = num_classes * target[mask] + pred[mask]
    cm = torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return cm


def metrics_from_confmat(cm: torch.Tensor) -> dict[str, float | list[float]]:
    cm = cm.float()
    tp = torch.diag(cm)
    row_sum = cm.sum(dim=1)
    col_sum = cm.sum(dim=0)
    union = row_sum + col_sum - tp
    iou = tp / union.clamp_min(1.0)
    pixel_acc = tp.sum() / cm.sum().clamp_min(1.0)
    mean_acc = (tp / row_sum.clamp_min(1.0)).mean()
    return {
        "miou": float(iou.mean().item()),
        "pixel_acc": float(pixel_acc.item()),
        "mean_acc": float(mean_acc.item()),
        "per_class_iou": [float(x.item()) for x in iou],
    }


@torch.no_grad()
def update_confmat_from_logits(cm: torch.Tensor, logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    pred = torch.argmax(logits, dim=1)
    return cm + confusion_matrix(pred.cpu(), target.cpu(), num_classes=num_classes)
