from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petcls.config import load_config, update_config
from petcls.data import build_transforms
from petcls.models import build_model
from petcls.utils import load_model_weights, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a single pet image")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = update_config(cfg, {"data_dir": args.data_dir, "device": args.device})
    device = resolve_device(str(cfg.device))

    # Construct dataset only to read official class names. download=True also guarantees ./data availability.
    ds = datasets.OxfordIIITPet(root=str(cfg.data_dir), split="trainval", target_types="category", download=True)
    class_names = ds.classes

    _, eval_tf = build_transforms(int(cfg.img_size))
    image = Image.open(args.image).convert("RGB")
    x = eval_tf(image).unsqueeze(0).to(device)

    model = build_model(
        arch=str(cfg.arch),
        num_classes=len(class_names),
        pretrained=False,
        attention=str(cfg.attention),
    ).to(device)
    load_model_weights(model, args.checkpoint, device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1)[0]
        values, indices = probs.topk(args.topk)
    for prob, idx in zip(values.tolist(), indices.tolist()):
        print(f"{class_names[idx]}\t{prob:.4f}")


if __name__ == "__main__":
    main()
