# Computer Vision Homework 2


---

## task1: Oxford-IIIT Pet Recognition

### Folder Structure

```text
task1/
├── configs/
│   ├── resnet18_baseline.yaml
│   ├── resnet34_baseline.yaml
│   ├── resnet18_scratch.yaml
│   ├── resnet18_se.yaml
│   ├── resnet18_cbam.yaml
│   ├── vit_tiny.yaml
│   └── swin_t.yaml
├── scripts/
│   └── run_all.sh
├── tools/
│   ├── train.py
│   ├── evaluate.py
│   ├── infer_image.py
│   └── sweep_lr_epochs.py
├── petcls/
│   ├── config.py
│   ├── data.py
│   ├── engine.py
│   ├── metrics.py
│   ├── utils.py
│   └── models/
│       ├── attention.py
│       ├── resnet_attn.py
│       ├── timm_models.py
│       └── factory.py
└── requirements.txt
```

### Running Commands

Create and activate the environment:

```bash
pip install -r requirements.txt
```

Optional wandb login:

```bash
wandb login
```

Test hyperparams:

```bash
python tools/train.py --config configs/hparam/resnet18_ep10_lr1e-3_adam.yaml
python tools/train.py --config configs/hparam/resnet18_ep20_lr1e-3_adam.yaml
python tools/train.py --config configs/hparam/resnet18_ep30_lr1e-3_adam.yaml
python tools/train.py --config configs/hparam/resnet18_ep30_lr1e-3_sgd.yaml
python tools/train.py --config configs/hparam/resnet18_ep30_lr1e-4_adam.yaml
python tools/train.py --config configs/hparam/resnet18_ep30_lr5e-4_adam.yaml
```

Run all baselines:

```bash
python tools/train.py --config configs/resnet18_baseline.yaml
python tools/train.py --config configs/resnet34_baseline.yaml
python tools/train.py --config configs/resnet18_scratch.yaml
python tools/train.py --config configs/resnet18_se.yaml
python tools/train.py --config configs/resnet18_cbam.yaml
python tools/train.py --config configs/vit_tiny.yaml
python tools/train.py --config configs/swin_t.yaml
```

---

## task2: VisDrone YOLOv8 Detection, Tracking, and Line-Crossing Counting

### Folder Structure

```text
task2/
├── configs/
│   └── default.yaml
├── docs/
│   └── experiment_explanation.md
├── tools/
│   ├── prepare_data.py
│   ├── train_detector.py
│   ├── run_tracking.py
│   ├── analyze_occlusion.py
│   └── count_crossing.py
├── src/
│   └── aerial_mot/
│       ├── constants.py
│       ├── utils.py
│       ├── data/
│       │   └── visdrone.py
│       ├── training.py
│       ├── tracking.py
│       ├── occlusion.py
│       └── counting.py
└── requirements.txt
```

### Running Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional wandb login:

```bash
wandb login
```

Train the YOLOv8 detector on VisDrone:

```bash
python tools/train_detector.py --config configs/default.yaml
```

Run video tracking:

```bash
python tools/run_tracking.py \
  --weights runs/visdrone_yolov8n/weights/best.pt \
  --video assets/demo.mp4 \
  --output outputs/tracks/demo_tracked.mp4 \
  --save-csv outputs/tracks/demo_tracks.csv \
  --tracker bytetrack.yaml \
  --conf 0.25 \
  --iou 0.50
```

Analyze occlusion and possible ID switches:

```bash
python tools/analyze_occlusion.py \
  --video outputs/tracks/demo_tracked.mp4 \
  --tracks outputs/tracks/demo_tracks.csv \
  --output-dir outputs/occlusion \
  --num-frames 4
```

Run line-crossing counting with the default center vertical line:

```bash
python tools/count_crossing.py \
  --weights runs/visdrone_yolov8n/weights/best.pt \
  --video assets/demo.mp4 \
  --output outputs/counting/demo_counted.mp4 \
  --save-csv outputs/counting/demo_crossings.csv
```

Run line-crossing counting with a manually specified line:

```bash
python tools/count_crossing.py \
  --weights runs/visdrone_yolov8n/weights/best.pt \
  --video assets/demo.mp4 \
  --line 100 500 1100 500 \
  --output outputs/counting/demo_counted.mp4 \
  --save-csv outputs/counting/demo_crossings.csv
```

---

## task3: Oxford-IIIT Pet U-Net Segmentation

### Folder Structure

```text
task3/
├── configs/
│   ├── ce.yaml
│   ├── dice.yaml
│   ├── ce_dice.yaml
│   ├── weighted_ce.yaml
│   └── debug.yaml
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── segmentation/
│   ├── datasets.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train_utils.py
│   ├── visualize.py
│   └── models/
│       └── unet.py
└── requirements.txt
```

### Running Commands

Create and activate the environment:

```bash
pip install -r requirements.txt
wandb login
```

Train with Cross-Entropy Loss:

```bash
python scripts/train.py --config configs/ce.yaml --run-name unet_ce --wandb
```

Train with Dice Loss:

```bash
python scripts/train.py --config configs/dice.yaml --run-name unet_dice --wandb
```

Train with Cross-Entropy + Dice Loss:

```bash
python scripts/train.py --config configs/ce_dice.yaml --run-name unet_ce_dice --wandb
```
