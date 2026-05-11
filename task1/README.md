# Oxford-IIIT Pet Recognition for CV HW2

This repository implements **Task 1: fine-tuning ImageNet-pretrained CNNs for pet recognition**.
It supports:

- ResNet-18 / ResNet-34 baseline with ImageNet pretrained weights
- ResNet-18 from random initialization for pretrained-weight ablation
- ResNet-18 + SE-block
- ResNet-18 + CBAM
- ViT-Tiny
- Swin-Tiny / Swin-T
- automatic Oxford-IIIT Pet download to `./data`
- wandb logging
- tqdm progress bars
- default device `cuda:0`

The classification target is the 37-category Oxford-IIIT Pet category label.

---

## 1. Environment

```bash
conda create -n pet_hw2 python=3.10 -y
conda activate pet_hw2
pip install -r requirements.txt
```

If you want wandb visualization:

```bash
wandb login
```

To disable wandb for a quick test:

```bash
python tools/train.py --config configs/resnet18_baseline.yaml --no-wandb
```

---

## 2. Dataset

No manual download is required. The first run automatically downloads Oxford-IIIT Pet to:

```text
./data
```

The official `trainval` split is split into train/validation by `val_ratio`; the official `test` split is used for final testing.

Default split:

```text
train = 85% of official trainval
val   = 15% of official trainval
test  = official test split
```

---

## 3. Quick Start

Train the default baseline:

```bash
python tools/train.py --config configs/resnet18_baseline.yaml
```

Train all required variants:

```bash
bash scripts/run_all.sh
```

Evaluate a checkpoint:

```bash
python tools/evaluate.py \
  --config configs/resnet18_baseline.yaml \
  --checkpoint outputs/resnet18_baseline_pretrained/best.pt \
  --split test
```

Predict one image:

```bash
python tools/infer_image.py \
  --config configs/resnet18_baseline.yaml \
  --checkpoint outputs/resnet18_baseline_pretrained/best.pt \
  --image /path/to/pet.jpg
```

---

## 4. Implemented Model Variants

| Config | Model | Pretrained | Attention / Transformer | Purpose |
|---|---|---:|---|---|
| `configs/resnet18_baseline.yaml` | ResNet-18 | yes | none | Baseline |
| `configs/resnet34_baseline.yaml` | ResNet-34 | yes | none | Deeper CNN baseline |
| `configs/resnet18_scratch.yaml` | ResNet-18 | no | none | Pretraining ablation |
| `configs/resnet18_se.yaml` | ResNet-18 | yes | SE-block | Channel attention |
| `configs/resnet18_cbam.yaml` | ResNet-18 | yes | CBAM | Channel + spatial attention |
| `configs/vit_tiny.yaml` | ViT-Tiny | yes | Transformer | Lightweight ViT comparison |
| `configs/swin_t.yaml` | Swin-T | yes | Transformer | Hierarchical transformer comparison |

---

## 5. Module Design

```text
petcls/
  config.py              # YAML config loading/saving and CLI override merging
  data.py                # Oxford-IIIT Pet download, transforms, train/val/test dataloaders
  engine.py              # train_one_epoch and evaluate loops with tqdm
  metrics.py             # top-k accuracy
  utils.py               # seed, device, parameter groups, checkpoint, JSON dumping
  models/
    attention.py         # SEBlock and CBAM implementation
    resnet_attn.py       # ResNet-18/34 baseline + optional SE/CBAM insertion
    timm_models.py       # ViT-Tiny and Swin-T via timm
    factory.py           # unified build_model interface

tools/
  train.py               # training entrypoint, wandb logging, checkpoint saving
  evaluate.py            # evaluation entrypoint
  infer_image.py         # single-image inference
  sweep_lr_epochs.py     # simple grid search for LR/epoch analysis

configs/                 # experiment configuration files
scripts/                 # convenient shell scripts
```

---

## 6. Training Logic

For pretrained models, the code uses differential learning rates:

```text
classifier head LR = lr
backbone LR        = backbone_lr
```

This matches the fine-tuning setting where the new output layer is trained from scratch while the ImageNet-pretrained backbone is updated more conservatively.

Default optimizer and scheduler:

```text
optimizer = AdamW
scheduler = CosineAnnealingLR
loss      = CrossEntropyLoss
metric    = Accuracy / Acc@1, also logs Acc@5
```

---

## 7. wandb Logging

Each run logs:

```text
train/loss
train/acc1
train/acc5
val/loss
val/acc1
val/acc5
lr_head
lr_backbone
test/loss
test/acc1
test/acc5
```

Default wandb project:

```text
cv_hw2_pet_recognition
```

Change it in each YAML config:

```yaml
wandb_project: cv_hw2_pet_recognition
```

---

## 8. Hyperparameter Analysis

A simple LR/epoch grid search is included:

```bash
python tools/sweep_lr_epochs.py \
  --config configs/resnet18_baseline.yaml \
  --lrs 0.001 0.0005 0.0001 \
  --backbone-lrs 0.0001 0.00005 0.00001 \
  --epochs 10 20 30
```

You can compare wandb curves and the generated `outputs/<run_name>/history.json` files.

---

## 9. Output Files

Each run writes to:

```text
outputs/<run_name>/
  config.yaml
  best.pt
  last.pt
  history.json
  test_metrics.json
```

`best.pt` is selected by validation Acc@1.

---

## 10. Suggested Report Table

| Model | Pretrained | Attention | Epochs | LR / Backbone LR | Val Acc@1 | Test Acc@1 |
|---|---:|---|---:|---|---:|---:|
| ResNet-18 | yes | none | 30 | 1e-3 / 1e-4 | fill in | fill in |
| ResNet-18 | no | none | 60 | 1e-3 / 1e-3 | fill in | fill in |
| ResNet-18 | yes | SE | 30 | 1e-3 / 1e-4 | fill in | fill in |
| ResNet-18 | yes | CBAM | 30 | 1e-3 / 1e-4 | fill in | fill in |
| ViT-Tiny | yes | Transformer | 30 | 5e-4 / 5e-5 | fill in | fill in |
| Swin-T | yes | Transformer | 30 | 5e-4 / 5e-5 | fill in | fill in |

In the final PDF report, include wandb screenshots of loss and Accuracy curves.
