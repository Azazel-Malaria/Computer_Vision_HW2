from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segmentation.config import load_config
from segmentation.datasets import CLASS_NAMES, DataConfig, build_loaders
from segmentation.losses import build_loss
from segmentation.metrics import metrics_from_confmat, update_confmat_from_logits
from segmentation.models import UNet
from segmentation.train_utils import get_device, load_model_state, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained U-Net checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    total_loss, total_seen = 0.0, 0
    for images, masks in tqdm(loader, desc="evaluate"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item()) * images.size(0)
        total_seen += images.size(0)
        cm = update_confmat_from_logits(cm, logits, masks, num_classes)
    metrics = metrics_from_confmat(cm)
    metrics["loss"] = total_loss / max(1, total_seen)
    return metrics


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    raw_ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = load_config(args.config) if args.config else raw_ckpt.get("config")
    if cfg is None:
        raise ValueError("No config found. Pass --config when checkpoint does not store config.")
    set_seed(int(cfg.get("experiment", {}).get("seed", 42)))

    data_cfg = DataConfig(**cfg.get("data", {}))
    _, val_loader, test_loader = build_loaders(data_cfg, download=True)
    loader = val_loader if args.split == "val" else test_loader

    model_cfg = cfg.get("model", {})
    num_classes = int(model_cfg.get("num_classes", 3))
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=num_classes,
        base_channels=int(model_cfg.get("base_channels", 32)),
    ).to(device)
    load_model_state(args.checkpoint, model, device)

    loss_cfg = cfg.get("loss", {})
    criterion = build_loss(
        name=loss_cfg.get("name", "ce"),
        num_classes=num_classes,
        class_weights=loss_cfg.get("class_weights", None),
        ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
    ).to(device)

    metrics = evaluate(model, loader, criterion, device, num_classes)
    named = {**{k: v for k, v in metrics.items() if k != "per_class_iou"}}
    named.update({f"iou_{name}": metrics["per_class_iou"][i] for i, name in enumerate(CLASS_NAMES[:num_classes])})
    print(json.dumps(named, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(named, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
