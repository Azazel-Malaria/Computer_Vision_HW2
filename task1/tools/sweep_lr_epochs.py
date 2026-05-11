from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple grid search for LR/epoch combinations")
    parser.add_argument("--config", type=str, default="configs/resnet18_baseline.yaml")
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 5e-4, 1e-4])
    parser.add_argument("--backbone-lrs", type=float, nargs="+", default=[1e-4, 5e-5, 1e-5])
    parser.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--extra", type=str, nargs=argparse.REMAINDER, default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for lr in args.lrs:
        for backbone_lr in args.backbone_lrs:
            for epochs in args.epochs:
                cmd = [
                    sys.executable,
                    str(ROOT / "tools" / "train.py"),
                    "--config",
                    str(ROOT / args.config),
                    "--lr",
                    str(lr),
                    "--backbone-lr",
                    str(backbone_lr),
                    "--epochs",
                    str(epochs),
                ] + args.extra
                print("Running:", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
