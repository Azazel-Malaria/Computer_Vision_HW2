from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import torch


MASK_COLORS = np.array(
    [
        [220, 20, 60],   # pet
        [70, 130, 180],  # background
        [255, 215, 0],   # boundary
    ],
    dtype=np.uint8,
)


def denormalize(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img.device).view(3, 1, 1)
    img = (img * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).cpu().numpy()


def colorize_mask(mask: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask).astype(np.int64)
    mask = np.clip(mask, 0, len(MASK_COLORS) - 1)
    return MASK_COLORS[mask]


def save_prediction_grid(images: torch.Tensor, targets: torch.Tensor, preds: torch.Tensor, out_path: str | Path, max_items: int = 4) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_items, images.size(0))
    fig, axes = plt.subplots(nrows=n, ncols=3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    for i in range(n):
        axes[i, 0].imshow(denormalize(images[i]))
        axes[i, 0].set_title("image")
        axes[i, 1].imshow(colorize_mask(targets[i]))
        axes[i, 1].set_title("ground truth")
        axes[i, 2].imshow(colorize_mask(preds[i]))
        axes[i, 2].set_title("prediction")
        for j in range(3):
            axes[i, j].axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
