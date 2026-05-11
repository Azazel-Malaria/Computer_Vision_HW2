from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segmentation.config import load_config
from segmentation.datasets import CLASS_NAMES, DataConfig, build_loaders
from segmentation.losses import build_loss
from segmentation.metrics import metrics_from_confmat, update_confmat_from_logits
from segmentation.models import UNet
from segmentation.train_utils import count_parameters, ensure_wandb, get_device, save_checkpoint, set_seed
from segmentation.visualize import save_prediction_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a from-scratch U-Net on Oxford-IIIT Pet trimap segmentation.")
    parser.add_argument("--config", type=str, default="configs/ce.yaml")
    parser.add_argument("--run-name", type=str, default=None, help="wandb/output run name.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--loss", type=str, choices=["ce", "dice", "ce_dice"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--download", action="store_true", default=True)
    return parser.parse_args()


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg.setdefault("experiment", {})
    cfg.setdefault("data", {})
    cfg.setdefault("model", {})
    cfg.setdefault("optim", {})
    cfg.setdefault("loss", {})
    cfg.setdefault("logging", {})

    if args.run_name:
        cfg["experiment"]["name"] = args.run_name
    if args.data_dir:
        cfg["data"]["data_dir"] = args.data_dir
    if args.output_dir:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.loss:
        cfg["loss"]["name"] = args.loss
    if args.epochs is not None:
        cfg["optim"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["optim"]["lr"] = args.lr
    if args.device:
        cfg["experiment"]["device"] = args.device
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.wandb:
        cfg["logging"]["wandb"] = True
    if args.no_wandb:
        cfg["logging"]["wandb"] = False
    return cfg


def train_one_epoch(model, loader, criterion, optimizer, device, num_classes: int, scaler=None) -> dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_seen = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)

    pbar = tqdm(loader, desc="train", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_seen += batch_size
        cm = update_confmat_from_logits(cm, logits.detach(), masks.detach(), num_classes)
        pbar.set_postfix(loss=total_loss / max(1, total_seen))

    metrics = metrics_from_confmat(cm)
    metrics["loss"] = total_loss / max(1, total_seen)
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int, desc: str = "val") -> tuple[dict[str, Any], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    model.eval()
    total_loss = 0.0
    total_seen = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    first_batch = None

    pbar = tqdm(loader, desc=desc, leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        preds = torch.argmax(logits, dim=1)

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_seen += batch_size
        cm = update_confmat_from_logits(cm, logits, masks, num_classes)
        if first_batch is None:
            first_batch = (images.detach().cpu(), masks.detach().cpu(), preds.detach().cpu())
        pbar.set_postfix(loss=total_loss / max(1, total_seen))

    metrics = metrics_from_confmat(cm)
    metrics["loss"] = total_loss / max(1, total_seen)
    return metrics, first_batch


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    seed = int(cfg.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(cfg.get("experiment", {}).get("device", "auto"))

    run_name = cfg.get("experiment", {}).get("name") or f"unet_{cfg.get('loss', {}).get('name', 'ce')}"
    output_root = Path(cfg.get("experiment", {}).get("output_dir", "./outputs"))
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = DataConfig(**cfg.get("data", {}))
    train_loader, val_loader, test_loader = build_loaders(data_cfg, download=args.download)

    model_cfg = cfg.get("model", {})
    num_classes = int(model_cfg.get("num_classes", 3))
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=num_classes,
        base_channels=int(model_cfg.get("base_channels", 32)),
    ).to(device)

    loss_cfg = cfg.get("loss", {})
    criterion = build_loss(
        name=loss_cfg.get("name", "ce"),
        num_classes=num_classes,
        class_weights=loss_cfg.get("class_weights", None),
        ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
    ).to(device)

    optim_cfg = cfg.get("optim", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg.get("lr", 1e-3)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(optim_cfg.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(optim_cfg.get("min_lr", 1e-6)))

    use_amp = bool(optim_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    wb_run = ensure_wandb(cfg, run_name)
    if wb_run is not None:
        wb_run.summary["num_parameters"] = count_parameters(model)
        wb_run.summary["class_names"] = CLASS_NAMES

    print(f"Run: {run_name}")
    print(f"Device: {device}")
    print(f"Train/Val/Test batches: {len(train_loader)}/{len(val_loader)}/{len(test_loader)}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Loss: {loss_cfg.get('name', 'ce')}")

    best_miou = -1.0
    history = []
    image_log_interval = int(cfg.get("logging", {}).get("image_log_interval", 5))

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes, scaler=scaler)
        val_metrics, val_batch = evaluate(model, val_loader, criterion, device, num_classes, desc="val")
        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            **{f"train/{k}": v for k, v in train_metrics.items() if k != "per_class_iou"},
            **{f"val/{k}": v for k, v in val_metrics.items() if k != "per_class_iou"},
        }
        for i, name in enumerate(CLASS_NAMES[:num_classes]):
            record[f"val/iou_{name}"] = val_metrics["per_class_iou"][i]

        history.append(record)
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_mIoU={val_metrics['miou']:.4f} val_pixAcc={val_metrics['pixel_acc']:.4f}"
        )

        if wb_run is not None:
            log_record = dict(record)
            if val_batch is not None and (epoch == 1 or epoch % image_log_interval == 0 or epoch == epochs):
                grid_path = run_dir / "visualizations" / f"epoch_{epoch:03d}.png"
                images, targets, preds = val_batch
                save_prediction_grid(images, targets, preds, grid_path, max_items=4)
                try:
                    import wandb
                    log_record["val/predictions"] = wandb.Image(str(grid_path))
                except Exception:
                    pass
            wb_run.log(log_record, step=epoch)

        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_miou, cfg)
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, best_miou, cfg)

        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    # Final test evaluation with the last model. For report comparison, use val mIoU as required.
    test_metrics, _ = evaluate(model, test_loader, criterion, device, num_classes, desc="test")
    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    if wb_run is not None:
        wb_run.log({f"test/{k}": v for k, v in test_metrics.items() if k != "per_class_iou"}, step=epochs + 1)
        wb_run.summary["best_val_miou"] = best_miou
        wb_run.summary["test_miou_last"] = test_metrics["miou"]
        wb_run.finish()

    print(f"Best val mIoU: {best_miou:.4f}")
    print(f"Checkpoints saved to: {run_dir}")


if __name__ == "__main__":
    main()
