from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from petcls.config import load_config, save_config, update_config
from petcls.data import get_dataloaders
from petcls.engine import evaluate, train_one_epoch
from petcls.models import build_model
from petcls.utils import build_param_groups, count_parameters, dump_json, resolve_device, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Oxford-IIIT Pet classifiers")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--optimizer", type=str, default='sgd')
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def build_optimizer(cfg, model):
    param_groups = build_param_groups(
        model,
        lr=float(cfg.lr),
        backbone_lr=float(cfg.backbone_lr),
        weight_decay=float(cfg.weight_decay),
    )
    opt_name = str(cfg.optimizer).lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(param_groups)
    if opt_name == "sgd":
        return torch.optim.SGD(param_groups, momentum=0.9, nesterov=True)
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")


def build_scheduler(cfg, optimizer):
    scheduler_name = str(cfg.scheduler).lower()
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(cfg.epochs),
            eta_min=float(cfg.get("min_lr", 1e-6)),
        )
    if scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.2)
    if scheduler_name in {"none", "null"}:
        return None
    raise ValueError(f"Unsupported scheduler: {cfg.scheduler}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = update_config(
        cfg,
        {
            "data_dir": args.data_dir,
            "output_dir": args.output_dir,
            "device": args.device,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "backbone_lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
        },
    )
    if args.no_wandb:
        cfg.wandb = False

    set_seed(int(cfg.seed))
    device = resolve_device(str(cfg.device))

    run_name = str(cfg.get("run_name", f"{cfg.arch}_{cfg.attention}"))
    output_dir = Path(cfg.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        data_dir=str(cfg.data_dir),
        img_size=int(cfg.img_size),
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        val_ratio=float(cfg.val_ratio),
        seed=int(cfg.seed),
    )
    cfg.num_classes = int(meta["num_classes"])

    model = build_model(
        arch=str(cfg.arch),
        num_classes=int(cfg.num_classes),
        pretrained=bool(cfg.pretrained),
        attention=str(cfg.attention),
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Model: arch={cfg.arch}, attention={cfg.attention}, pretrained={cfg.pretrained}")
    print(f"Dataset: {meta}")
    print(f"Parameters: total={total_params:,}, trainable={trainable_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.amp) and device.type == "cuda")

    start_epoch = 1
    best_acc = 0.0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_acc = float(ckpt.get("best_acc", 0.0))
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}, best_acc={best_acc:.2f}")

    use_wandb = bool(cfg.wandb)
    if use_wandb:
        import wandb

        wandb.init(
            project=str(cfg.wandb_project),
            entity=cfg.get("wandb_entity", None),
            name=run_name,
            config=dict(cfg) | meta | {"total_params": total_params, "trainable_params": trainable_params},
        )
        wandb.watch(model, log="gradients", log_freq=200)

    history = []
    for epoch in range(start_epoch, int(cfg.epochs) + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch=epoch,
            scaler=scaler,
            use_amp=bool(cfg.amp),
        )
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            split="val",
            use_amp=bool(cfg.amp),
        )
        if scheduler is not None:
            scheduler.step()

        current_lr_head = optimizer.param_groups[-1]["lr"]
        current_lr_backbone = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "lr_head": current_lr_head,
            "lr_backbone": current_lr_backbone,
            "train/loss": train_metrics["loss"],
            "train/acc1": train_metrics["acc1"],
            "train/acc5": train_metrics["acc5"],
            "val/loss": val_metrics["loss"],
            "val/acc1": val_metrics["acc1"],
            "val/acc5": val_metrics["acc5"],
        }
        history.append(record)
        print(record)

        if use_wandb:
            import wandb

            wandb.log(record, step=epoch)

        save_checkpoint(output_dir / "last.pt", model, optimizer, scheduler, epoch, best_acc, cfg)
        if val_metrics["acc1"] > best_acc:
            best_acc = val_metrics["acc1"]
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, epoch, best_acc, cfg)
            print(f"New best val Acc@1: {best_acc:.2f}. Saved to {output_dir / 'best.pt'}")

        dump_json({"history": history, "best_val_acc1": best_acc, "meta": meta}, output_dir / "history.json")

    best_ckpt = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    test_metrics = evaluate(model, test_loader, criterion, device, split="test", use_amp=bool(cfg.amp))
    dump_json({"test": test_metrics, "best_val_acc1": best_acc}, output_dir / "test_metrics.json")
    print(f"Final test metrics from best checkpoint: {test_metrics}")
    if use_wandb:
        import wandb

        wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
        wandb.finish()


if __name__ == "__main__":
    main()
