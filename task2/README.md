# VisDrone YOLOv8 检测、视频多目标跟踪与越线计数

这个代码包完成课程作业中“场景目标检测与视频多目标跟踪”的完整流程：

1. 使用 VisDrone2019-DET 微调 YOLOv8 检测模型；
2. 对 10-30 秒测试视频逐帧检测与多目标跟踪，输出 Bounding Box、类别和稳定 Tracking ID；
3. 自动选取遮挡或密集交汇片段，导出连续 3-4 帧可视化图和 ID 跳变分析；
4. 在视频中设置虚拟线，基于 Tracking ID 连续性统计越线目标总数；
5. 使用 wandb 记录训练/验证 loss、mAP 等曲线，便于报告截图。

> 注意：本工程所有默认路径都不包含 `task2`。数据集缺失时默认下载到 `./data`。

## 1. 环境配置

建议使用 Python 3.9+ 与 CUDA 版 PyTorch。先创建环境，然后安装依赖：

```bash
pip install -r requirements.txt
```

如果要使用 wandb：

```bash
wandb login
```

离线或校园网不稳定时，也可以先手动下载 VisDrone zip 文件，放到 `./data/archives/`，文件名保持：

```text
VisDrone2019-DET-train.zip
VisDrone2019-DET-val.zip
VisDrone2019-DET-test-dev.zip   # 可选
```

然后运行数据准备脚本即可。

## 2. 目录结构

```text
visdrone_yolo_mot/
├── configs/
│   └── default.yaml
├── docs/
│   └── experiment_explanation.md
├── requirements.txt
├── tools/
│   ├── prepare_data.py
│   ├── train_detector.py
│   ├── run_tracking.py
│   ├── analyze_occlusion.py
│   └── count_crossing.py
└── src/
    └── aerial_mot/
        ├── constants.py
        ├── utils.py
        ├── data/visdrone.py
        ├── training.py
        ├── tracking.py
        ├── occlusion.py
        └── counting.py
```

## 3. 四条核心运行指令

下面四条命令分别对应：训练检测模型、视频跟踪、遮挡/ID 跳变分析、越线计数。

### 3.1 训练：VisDrone 上微调 YOLOv8

```bash
python tools/train_detector.py --config configs/default.yaml
```

说明：若 `./data/VisDrone` 不存在，脚本会自动下载 VisDrone2019-DET train/val 到 `./data`，转换为 YOLO 标签格式，然后开始训练。训练结果默认保存在：

```text
runs/visdrone_yolov8n/weights/best.pt
runs/visdrone_yolov8n/weights/last.pt
```

### 3.2 视频跟踪：输出 Bounding Box、类别与 Tracking ID

把自己的 10-30 秒测试视频放到任意路径，例如 `assets/demo.mp4`，然后运行：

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

输出：

- `outputs/tracks/demo_tracked.mp4`：带检测框、类别与 Tracking ID 的视频；
- `outputs/tracks/demo_tracks.csv`：逐帧跟踪结果，包括 frame、track_id、class、conf、xyxy、center。

### 3.3 遮挡与 ID 跳变分析：导出连续 3-4 帧画面

```bash
python tools/analyze_occlusion.py \
  --video outputs/tracks/demo_tracked.mp4 \
  --tracks outputs/tracks/demo_tracks.csv \
  --output-dir outputs/occlusion \
  --num-frames 4
```

输出：

- `outputs/occlusion/occlusion_panel.jpg`：连续 4 帧拼接图；
- `outputs/occlusion/occlusion_report.md`：遮挡场景、ID 是否保持、是否存在疑似 ID switch 的文字分析。

### 3.4 越线计数：统计跨越虚拟线的目标总数

默认使用视频中央竖线：

```bash
python tools/count_crossing.py \
  --weights runs/visdrone_yolov8n/weights/best.pt \
  --video assets/demo.mp4 \
  --output outputs/counting/demo_counted.mp4 \
  --save-csv outputs/counting/demo_crossings.csv
```

也可以手动指定线段，例如从 `(100, 500)` 到 `(1100, 500)` 的水平线：

```bash
python tools/count_crossing.py \
  --weights runs/visdrone_yolov8n/weights/best.pt \
  --video assets/demo.mp4 \
  --line 100 500 1100 500 \
  --output outputs/counting/demo_counted.mp4 \
  --save-csv outputs/counting/demo_crossings.csv
```

输出：

- `outputs/counting/demo_counted.mp4`：带虚拟线与实时累计计数的视频；
- `outputs/counting/demo_crossings.csv`：每次越线事件的帧号、Tracking ID、类别、方向与累计数。

## 4. 实验配置说明

默认配置文件：`configs/default.yaml`。

关键参数：

```yaml
model:
  pretrained: yolov8n.pt
  imgsz: 640

train:
  epochs: 50
  batch: 16
  optimizer: SGD
  lr0: 0.005
  weight_decay: 0.0005
  project_name: visdrone_yolov8n

track:
  tracker: bytetrack.yaml
  conf: 0.25
  iou: 0.50

wandb:
  enabled: true
  project: cv-hw-visdrone
  run_name: yolov8n_visdrone
```

显存不足时建议优先修改：

```yaml
train:
  batch: 8
model:
  imgsz: 512
```

若需要更高精度，可把 `model.pretrained` 改为 `yolov8s.pt` 或 `yolov8m.pt`，并增加 epoch。

## 5. wandb 记录

训练脚本会初始化 wandb，记录配置、训练/验证指标，并尝试上传 best 权重 artifact。报告中建议截图：

- train loss 曲线；
- validation mAP50 曲线；
- validation mAP50-95 曲线；
- precision / recall 曲线。

如果不想联网记录，可在 `configs/default.yaml` 中设置：

```yaml
wandb:
  enabled: false
```

## 6. 报告撰写建议

报告中应包含以下内容：

- 模型结构：YOLOv8 单阶段检测器 + ByteTrack/BoT-SORT 在线跟踪器；
- 数据集：VisDrone2019-DET，说明 10 个前景类别和 YOLO 格式转换；
- 实验设置：训练/验证划分、batch size、learning rate、optimizer、epoch、loss、mAP；
- wandb 可视化截图：loss 与 mAP 曲线；
- 视频跟踪截图：显示 Bounding Box、类别和 Tracking ID；
- 遮挡片段 3-4 帧拼接图与 ID switch 分析；
- 越线计数视频截图与最终计数；
- Github repo 链接与模型权重网盘链接。

更详细的理论说明和公式见：`docs/experiment_explanation.md`。
