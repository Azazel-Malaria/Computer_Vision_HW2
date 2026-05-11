#!/usr/bin/env bash
set -euo pipefail

python scripts/train.py --config configs/ce.yaml --run-name unet_ce --wandb
python scripts/train.py --config configs/dice.yaml --run-name unet_dice --wandb
python scripts/train.py --config configs/ce_dice.yaml --run-name unet_ce_dice --wandb
python scripts/train.py --config configs/weighted_ce.yaml --run-name unet_weighted_ce --wandb
