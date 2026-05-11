from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2

from aerial_mot.utils import ensure_dir, side_of_line


def count_crossing(
    weights: str | Path,
    video: str | Path,
    output_video: str | Path,
    save_csv: str | Path,
    line: tuple[float, float, float, float] | None = None,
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

    if line is None:
        line = (width / 2.0, 0.0, width / 2.0, float(height))

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    model = YOLO(str(weights))
    previous_side: dict[int, float] = {}
    counted_ids: set[int] = set()
    crossing_rows: list[dict[str, Any]] = []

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

    x1, y1, x2, y2 = [int(v) for v in line]
    frame_idx = -1
    for frame_idx, result in enumerate(results):
        frame = result.plot()
        boxes = getattr(result, "boxes", None)
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.detach().cpu().numpy().astype(int)
            xyxy = boxes.xyxy.detach().cpu().numpy()
            cls = boxes.cls.detach().cpu().numpy().astype(int)
            for track_id, box, class_id in zip(ids, xyxy, cls):
                bx1, by1, bx2, by2 = [float(v) for v in box]
                cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                current = side_of_line((cx, cy), line)
                previous = previous_side.get(int(track_id))
                if previous is not None and previous * current < 0 and int(track_id) not in counted_ids:
                    counted_ids.add(int(track_id))
                    direction = "positive_to_negative" if previous > 0 else "negative_to_positive"
                    crossing_rows.append(
                        {
                            "frame": frame_idx,
                            "track_id": int(track_id),
                            "class_id": int(class_id),
                            "cx": cx,
                            "cy": cy,
                            "direction": direction,
                            "count_total": len(counted_ids),
                        }
                    )
                previous_side[int(track_id)] = current
                cv2.circle(frame, (int(cx), int(cy)), 3, (0, 255, 255), -1)

        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            frame,
            f"Crossing count: {len(counted_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Crossing count: {len(counted_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()

    with open(save_csv, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(
            f,
            fieldnames=["frame", "track_id", "class_id", "cx", "cy", "direction", "count_total"],
        )
        writer_csv.writeheader()
        writer_csv.writerows(crossing_rows)

    summary = {
        "frames": frame_idx + 1,
        "line": line,
        "crossing_count": len(counted_ids),
        "counted_ids": sorted(counted_ids),
        "output_video": str(output_video),
        "crossing_csv": str(save_csv),
    }

    if wandb_project:
        try:
            import wandb

            run = wandb.init(project=wandb_project, name=f"counting_{video.stem}", reinit=True)
            wandb.log({"crossing_count": len(counted_ids)})
            if output_video.exists():
                wandb.log({"counting_video": wandb.Video(str(output_video), fps=fps, format="mp4")})
            run.finish()
        except Exception as exc:
            print(f"[wandb] counting log failed: {exc}")

    print(summary)
    return summary
