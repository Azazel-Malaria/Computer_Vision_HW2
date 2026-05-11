from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(device: str = "cuda:0") -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[Warning] CUDA is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device)


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_param_groups(
    model: torch.nn.Module,
    lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> List[dict]:
    """Use a larger LR for newly initialized classification heads.

    ResNet uses `fc`; timm ViT/Swin usually use `head` or `classifier`.
    """
    head_keywords = ("fc.", "head.", "classifier.")
    new_module_keywords = (".se.", ".cbam.", ".channel_attention.", ".spatial_attention.")
    head_params = []
    backbone_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_classifier = name.startswith(head_keywords) or ".head." in name or ".classifier." in name
        is_new_attention = any(key in name for key in new_module_keywords)
        if is_classifier or is_new_attention:
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": lr, "weight_decay": weight_decay})
    return groups


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    epoch: int,
    best_acc: float,
    cfg: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_acc": best_acc,
        "cfg": dict(cfg),
    }
    torch.save(state, path)


def load_model_weights(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> dict:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    return ckpt


def dump_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
