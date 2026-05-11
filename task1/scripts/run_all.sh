#!/usr/bin/env bash
set -e

CONFIGS=(
  configs/resnet18_baseline.yaml
  configs/resnet34_baseline.yaml
  configs/resnet18_scratch.yaml
  configs/resnet18_se.yaml
  configs/resnet18_cbam.yaml
  configs/vit_tiny.yaml
  configs/swin_t.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo "=============================="
  echo "Training ${cfg}"
  echo "=============================="
  python tools/train.py --config "${cfg}"
done
