from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from aerial_mot.utils import ensure_dir


def _class_names(model: Any) -> dict[int, str]:
    names = getattr(model, "names", {}) or {}
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def run_tracking(
    weights: str | Path,
    video: str | Path,
    output_video: str | Path,
    save_csv: str | Path,
    tracker: str = "bytetrack.yaml",
    conf: float = 0.25,
    iou: float = 0.50,
    imgsz: int = 640,
    device: str | int | None = None,
    max_det: int = 300,
    wandb_project: str | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    weights = Path(weights)
    video = Path(video)
    output_video = Path(output_video)
    save_csv = Path(save_csv)
    ensure_dir(output_video.parent)
    ensure_dir(save_csv.parent)

    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    model = YOLO(str(weights))
    names = _class_names(model)
    rows: list[dict[str, Any]] = []

    results = model.track(
        source=str(video),
        stream=True,
        persist=True,
        tracker=tracker,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        max_det=max_det,
        verbose=False,
    )

    frame_idx = -1
    for frame_idx, result in enumerate(results):
        annotated = result.plot()
        writer.write(annotated)

        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.id is None:
            continue
        ids = boxes.id.detach().cpu().numpy().astype(int)
        xyxy = boxes.xyxy.detach().cpu().numpy()
        cls = boxes.cls.detach().cpu().numpy().astype(int)
        confs = boxes.conf.detach().cpu().numpy()
        for track_id, box, class_id, score in zip(ids, xyxy, cls, confs):
            x1, y1, x2, y2 = [float(v) for v in box]
            rows.append(
                {
                    "frame": frame_idx,
                    "track_id": int(track_id),
                    "class_id": int(class_id),
                    "class_name": names.get(int(class_id), str(class_id)),
                    "conf": float(score),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cx": (x1 + x2) / 2.0,
                    "cy": (y1 + y2) / 2.0,
                }
            )

    writer.release()

    with open(save_csv, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "track_id",
                "class_id",
                "class_name",
                "conf",
                "x1",
                "y1",
                "x2",
                "y2",
                "cx",
                "cy",
            ],
        )
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    summary = {
        "frames": frame_idx + 1,
        "detections_with_id": len(rows),
        "unique_track_ids": len({r["track_id"] for r in rows}),
        "output_video": str(output_video),
        "track_csv": str(save_csv),
    }

    if wandb_project:
        try:
            import wandb

            run = wandb.init(project=wandb_project, name=f"tracking_{video.stem}", reinit=True)
            wandb.log(summary)
            if output_video.exists():
                wandb.log({"tracked_video": wandb.Video(str(output_video), fps=fps, format="mp4")})
            run.finish()
        except Exception as exc:
            print(f"[wandb] tracking log failed: {exc}")

    print(summary)
    return summary
