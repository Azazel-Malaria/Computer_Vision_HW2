from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_miou: float, cfg: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_miou": best_miou,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
        },
        path,
    )


def load_model_state(path: str | Path, model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    return ckpt


def ensure_wandb(cfg: dict[str, Any], run_name: str | None):
    use_wandb = bool(cfg.get("logging", {}).get("wandb", True))
    if not use_wandb:
        return None
    try:
        import wandb
    except Exception as exc:
        print(f"[WARN] wandb import failed: {exc}. Continue without wandb logging.")
        return None

    project = cfg.get("logging", {}).get("project", "pet-unet-segmentation")
    entity = cfg.get("logging", {}).get("entity", None)
    mode = cfg.get("logging", {}).get("mode", None)
    tags = cfg.get("logging", {}).get("tags", [])
    if mode:
        os.environ["WANDB_MODE"] = mode
    return wandb.init(project=project, entity=entity, name=run_name, config=cfg, tags=tags)
