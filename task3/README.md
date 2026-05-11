# Oxford-IIIT Pet U-Net Segmentation

本项目用于完成“从零搭建与损失函数工程：图像分割模型的像素级训练”。代码使用 PyTorch 基础 API 手写 U-Net，不使用任何预训练权重，并在 Oxford-IIIT Pet 三分类 trimap segmentation 上比较 CE、Dice、CE + Dice 三种损失配置的验证集 mIoU。

> 目录命名中没有使用 `task3`；数据集不存在时会由 `torchvision.datasets.OxfordIIITPet(..., download=True)` 自动下载到 `./data`。

## 1. 环境配置

```bash
conda create -n petseg python=3.10 -y
conda activate petseg
pip install -r requirements.txt
wandb login
```

如果服务器无法访问 wandb，可临时使用离线模式：

```bash
export WANDB_MODE=offline
```

## 2. 项目结构

```text
pet_unet_segmentation/
├── configs/
│   ├── ce.yaml              # 作业要求：Cross-Entropy Loss
│   ├── dice.yaml            # 作业要求：手动 Dice Loss
│   ├── ce_dice.yaml         # 作业要求：Cross-Entropy + Dice
│   ├── weighted_ce.yaml     # 额外像素不平衡对照实验
│   └── debug.yaml           # 快速检查 pipeline
├── scripts/
│   ├── train.py             # 训练入口，自动下载数据，记录 wandb
│   ├── evaluate.py          # 加载 best.pt/last.pt，在 val/test 上评估
│   └── visualize.py         # 保存预测可视化图
├── segmentation/
│   ├── datasets.py          # Oxford-IIIT Pet 三分类 mask 读取与变换
│   ├── losses.py            # CE、手写 Dice、CE+Dice
│   ├── metrics.py           # confusion matrix、mIoU、Pixel Accuracy
│   ├── train_utils.py       # seed、device、checkpoint、wandb 初始化
│   ├── visualize.py         # mask 上色与预测图保存
│   └── models/
│       └── unet.py          # 从零手写 U-Net
└── requirements.txt
```

## 3. 四条运行指令

作业文档要求比较三种损失配置：CE、Dice、CE+Dice。下面前三条是正式对比实验；第四条是额外的像素不平衡对照实验，报告中可作为补充消融，不影响三种主实验。

```bash
# 1) 仅 Cross-Entropy Loss
python scripts/train.py --config configs/ce.yaml --run-name unet_ce --wandb

# 2) 仅手动 Dice Loss
python scripts/train.py --config configs/dice.yaml --run-name unet_dice --wandb

# 3) Cross-Entropy Loss + Dice Loss
python scripts/train.py --config configs/ce_dice.yaml --run-name unet_ce_dice --wandb

# 4) 额外对照：Weighted Cross-Entropy，用于观察边界类像素不平衡影响
python scripts/train.py --config configs/weighted_ce.yaml --run-name unet_weighted_ce --wandb
```

快速检查 pipeline 是否能跑通：

```bash
python scripts/train.py --config configs/debug.yaml --run-name unet_debug --no-wandb
```

## 4. 评估与可视化

```bash
# 在验证集上评估 best checkpoint
python scripts/evaluate.py --checkpoint outputs/unet_ce_dice/best.pt --split val

# 在测试集上评估 best checkpoint
python scripts/evaluate.py --checkpoint outputs/unet_ce_dice/best.pt --split test

# 保存预测结果可视化
python scripts/visualize.py --checkpoint outputs/unet_ce_dice/best.pt --split val --output outputs/unet_ce_dice/prediction_grid.png
```

## 5. 模块功能说明

### `segmentation/models/unet.py`

实现经典 U-Net：

- `DoubleConv`：两层 `Conv2d + BatchNorm2d + ReLU`。
- `Down`：`MaxPool2d` 下采样后接 `DoubleConv`。
- `Up`：`ConvTranspose2d` 上采样，将 decoder feature 与 encoder skip feature 在通道维拼接，再接 `DoubleConv`。
- `UNet`：完整 encoder-decoder 结构，输出 `[B, 3, H, W]` logits。

该模型不调用 torchvision/timm 的预训练模型，也不加载任何预训练权重。

### `segmentation/datasets.py`

使用 `torchvision.datasets.OxfordIIITPet` 的 segmentation target。原始 trimap 像素值为 `{1,2,3}`，代码映射到 `{0,1,2}`：

- `0`: pet foreground
- `1`: background
- `2`: boundary / ambiguous contour

训练时使用随机水平翻转；图像 resize 用 bilinear，mask resize 用 nearest，避免类别值被插值污染。

### `segmentation/losses.py`

- `ce`: `torch.nn.CrossEntropyLoss`
- `dice`: 手动实现 multi-class Dice Loss
- `ce_dice`: `CrossEntropyLoss + DiceLoss`

multi-class Dice 对 logits 先做 softmax，再与 one-hot mask 计算每类 Dice：

```text
Dice_c = (2 * sum_i p_{i,c} y_{i,c} + smooth) / (sum_i p_{i,c} + sum_i y_{i,c} + smooth)
Loss = 1 - mean_c Dice_c
```

### `segmentation/metrics.py`

基于 confusion matrix 计算：

- Pixel Accuracy
- Mean Accuracy
- Per-class IoU
- mIoU

其中：

```text
IoU_c = TP_c / (TP_c + FP_c + FN_c)
mIoU = mean_c IoU_c
```

## 6. 默认实验配置

| 项目 | 默认值 |
|---|---|
| Dataset | Oxford-IIIT Pet trimap segmentation |
| Split | trainval 随机划分 85% train / 15% val，test 使用官方 test split |
| Image size | 256 x 256 |
| Classes | 3 |
| Model | U-Net from scratch |
| Base channels | 32 |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Scheduler | CosineAnnealingLR |
| Epochs | 50 |
| Batch size | 8 |
| Metrics | val loss, val Pixel Acc, val mIoU, per-class IoU |
| Logger | wandb |

显存不足时可降低：

```bash
python scripts/train.py --config configs/ce_dice.yaml --batch-size 4
```

训练更快但性能略低时可降低分辨率或通道数，例如修改 `configs/*.yaml` 中的 `image_size` 和 `base_channels`。

## 7. wandb 记录内容

每个 epoch 记录：

- `train/loss`, `train/miou`, `train/pixel_acc`
- `val/loss`, `val/miou`, `val/pixel_acc`
- `val/iou_pet`, `val/iou_background`, `val/iou_boundary`
- `lr`
- 每隔 `image_log_interval` 个 epoch 上传一组 image / ground truth / prediction 对比图

报告中可以截图 wandb 的 loss 曲线、mIoU 曲线、Pixel Accuracy 曲线和预测可视化图。

## 8. 提交建议

- GitHub repo 中保留本代码目录和 README。
- 训练完成后将 `outputs/<run-name>/best.pt` 上传网盘。
- PDF 报告中填入 GitHub 链接、模型权重链接、wandb 截图和三种损失配置的验证集 mIoU 对比表。
