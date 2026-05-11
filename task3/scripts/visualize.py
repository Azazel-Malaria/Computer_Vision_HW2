from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segmentation.datasets import DataConfig, build_loaders
from segmentation.models import UNet
from segmentation.train_utils import get_device, load_model_state
from segmentation.visualize import save_prediction_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save validation/test prediction grids.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    parser.add_argument("--output", type=str, default="outputs/prediction_grid.png")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-items", type=int, default=6)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config")
    if cfg is None:
        raise ValueError("Checkpoint does not contain config. Please use a checkpoint saved by scripts/train.py.")

    data_cfg = DataConfig(**cfg.get("data", {}))
    _, val_loader, test_loader = build_loaders(data_cfg, download=True)
    loader = val_loader if args.split == "val" else test_loader

    model_cfg = cfg.get("model", {})
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=int(model_cfg.get("num_classes", 3)),
        base_channels=int(model_cfg.get("base_channels", 32)),
    ).to(device)
    load_model_state(args.checkpoint, model, device)
    model.eval()

    images, masks = next(iter(loader))
    logits = model(images.to(device))
    preds = torch.argmax(logits, dim=1).cpu()
    save_prediction_grid(images, masks, preds, args.output, max_items=args.max_items)
    print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
