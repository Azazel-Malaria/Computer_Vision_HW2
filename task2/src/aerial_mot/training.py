from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from aerial_mot.data import prepare_visdrone
from aerial_mot.utils import ensure_dir, flatten_metrics, load_yaml, save_json, seed_everything


def _maybe_start_wandb(cfg: dict[str, Any], run_config: dict[str, Any]):
    wandb_cfg = cfg.get("wandb", {})
    if not wandb_cfg.get("enabled", True):
        return None
    try:
        import wandb

        os.environ.setdefault("WANDB_PROJECT", str(wandb_cfg.get("project", "cv-hw-visdrone")))
        if wandb_cfg.get("entity"):
            os.environ.setdefault("WANDB_ENTITY", str(wandb_cfg["entity"]))
        run = wandb.init(
            project=wandb_cfg.get("project", "cv-hw-visdrone"),
            entity=wandb_cfg.get("entity"),
            name=wandb_cfg.get("run_name", "yolov8n_visdrone"),
            config=run_config,
            reinit=True,
        )
        return run
    except Exception as exc:
        print(f"[wandb] disabled because initialization failed: {exc}")
        return None


def train_detector(config_path: str | Path) -> dict[str, Any]:
    from ultralytics import YOLO

    cfg = load_yaml(config_path)
    seed_everything(int(cfg.get("seed", 42)))

    paths = cfg.get("paths", {})
    dataset_cfg = cfg.get("dataset", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})

    data_yaml = prepare_visdrone(
        data_root=paths.get("data_root", "./data"),
        auto_download=bool(dataset_cfg.get("auto_download", True)),
        force_prepare=bool(dataset_cfg.get("force_prepare", False)),
        include_test_dev=bool(dataset_cfg.get("include_test_dev", False)),
    )

    run_root = ensure_dir(paths.get("run_root", "./runs"))
    project_name = str(train_cfg.get("project_name", "visdrone_yolov8n"))
    run_config = {
        "data_yaml": str(data_yaml),
        "model": model_cfg,
        "train": train_cfg,
        "dataset": dataset_cfg,
    }
    wandb_run = _maybe_start_wandb(cfg, run_config)

    model = YOLO(str(model_cfg.get("pretrained", "yolov8n.pt")))

    def _log_epoch(trainer):
        if wandb_run is None:
            return
        try:
            import wandb

            payload: dict[str, float] = {}
            metrics = getattr(trainer, "metrics", {}) or {}
            payload.update(flatten_metrics(metrics))
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                try:
                    loss_names = trainer.loss_names if hasattr(trainer, "loss_names") else []
                    values = tloss.detach().cpu().flatten().tolist()
                    for i, value in enumerate(values):
                        key = loss_names[i] if i < len(loss_names) else f"loss_{i}"
                        payload[f"train/{key}"] = float(value)
                except Exception:
                    pass
            if payload:
                wandb.log(payload, step=int(getattr(trainer, "epoch", 0)) + 1)
        except Exception:
            pass

    if wandb_run is not None:
        try:
            model.add_callback("on_fit_epoch_end", _log_epoch)
        except Exception:
            pass

    train_result = model.train(
        data=str(data_yaml),
        epochs=int(train_cfg.get("epochs", 50)),
        imgsz=int(model_cfg.get("imgsz", 640)),
        batch=int(train_cfg.get("batch", 16)),
        workers=int(train_cfg.get("workers", 8)),
        device=train_cfg.get("device", 0),
        optimizer=str(train_cfg.get("optimizer", "SGD")),
        lr0=float(train_cfg.get("lr0", 0.005)),
        lrf=float(train_cfg.get("lrf", 0.01)),
        momentum=float(train_cfg.get("momentum", 0.937)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0005)),
        patience=int(train_cfg.get("patience", 20)),
        amp=bool(train_cfg.get("amp", True)),
        close_mosaic=int(train_cfg.get("close_mosaic", 10)),
        project=str(run_root),
        name=project_name,
        exist_ok=True,
    )

    metrics = model.val(data=str(data_yaml), split="val", imgsz=int(model_cfg.get("imgsz", 640)))
    summary = flatten_metrics(metrics)
    summary["best_weights"] = str((run_root / project_name / "weights" / "best.pt").resolve())
    summary["last_weights"] = str((run_root / project_name / "weights" / "last.pt").resolve())
    save_json(summary, run_root / project_name / "train_summary.json")

    if wandb_run is not None:
        try:
            import wandb

            wandb.log({f"val/{k}": v for k, v in summary.items() if isinstance(v, float)})
            best_pt = Path(summary["best_weights"])
            if best_pt.exists():
                artifact = wandb.Artifact(f"{project_name}_best", type="model")
                artifact.add_file(str(best_pt))
                wandb.log_artifact(artifact)
            wandb.finish()
        except Exception:
            pass

    print("Training finished.")
    print(f"Best weights: {summary['best_weights']}")
    return {"train_result": str(train_result), "summary": summary}
