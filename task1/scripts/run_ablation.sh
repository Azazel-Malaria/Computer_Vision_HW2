#!/usr/bin/env bash
set -e
python tools/train.py --config configs/resnet18_baseline.yaml
python tools/train.py --config configs/resnet18_scratch.yaml
