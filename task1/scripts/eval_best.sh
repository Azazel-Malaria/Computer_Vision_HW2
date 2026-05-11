#!/usr/bin/env bash
set -e
CONFIG=${1:-configs/resnet18_baseline.yaml}
CKPT=${2:-outputs/resnet18_baseline_pretrained/best.pt}
python tools/evaluate.py --config "${CONFIG}" --checkpoint "${CKPT}" --split test
