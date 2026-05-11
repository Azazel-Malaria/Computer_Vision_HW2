from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petcls.config import load_config, update_config
from petcls.data import get_dataloaders
from petcls.engine import evaluate
from petcls.models import build_model
from petcls.utils import load_model_weights, resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on Oxford-IIIT Pet")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = update_config(cfg, {"data_dir": args.data_dir, "device": args.device, "batch_size": args.batch_size})
    set_seed(int(cfg.seed))
    device = resolve_device(str(cfg.device))

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        data_dir=str(cfg.data_dir),
        img_size=int(cfg.img_size),
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        val_ratio=float(cfg.val_ratio),
        seed=int(cfg.seed),
    )
    model = build_model(
        arch=str(cfg.arch),
        num_classes=int(meta["num_classes"]),
        pretrained=False,
        attention=str(cfg.attention),
    ).to(device)
    ckpt = load_model_weights(model, args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}. Epoch={ckpt.get('epoch', 'NA')}, best_acc={ckpt.get('best_acc', 'NA')}")

    criterion = nn.CrossEntropyLoss()
    loader = val_loader if args.split == "val" else test_loader
    metrics = evaluate(model, loader, criterion, device, split=args.split, use_amp=bool(cfg.amp))
    print(metrics)


if __name__ == "__main__":
    main()
