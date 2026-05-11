from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from aerial_mot.utils import bbox_iou_xyxy, ensure_dir


def _frame_groups(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {int(frame): group.copy() for frame, group in df.groupby("frame")}


def _max_pair_iou(group: pd.DataFrame) -> float:
    boxes = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    ids = group["track_id"].to_numpy(dtype=int)
    best = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if ids[i] == ids[j]:
                continue
            best = max(best, bbox_iou_xyxy(tuple(boxes[i]), tuple(boxes[j])))
    return best


def _select_window(df: pd.DataFrame, num_frames: int) -> list[int]:
    groups = _frame_groups(df)
    if not groups:
        return []
    frame_ids = sorted(groups)
    scores = {}
    for f in frame_ids:
        group = groups[f]
        # High IoU indicates occlusion; many close boxes indicate dense crossing.
        scores[f] = _max_pair_iou(group) + 0.015 * len(group)
    best_start = max(frame_ids, key=lambda f: sum(scores.get(k, 0.0) for k in range(f, f + num_frames)))
    selected = [f for f in range(best_start, best_start + num_frames) if f in groups]
    if len(selected) < num_frames:
        # Fill with closest available frames if there are dropped frames in the csv.
        remain = [f for f in frame_ids if f not in selected]
        remain.sort(key=lambda f: abs(f - best_start))
        selected = sorted((selected + remain)[:num_frames])
    return selected


def _id_switch_candidates(df: pd.DataFrame, selected: list[int], iou_thr: float = 0.45) -> list[str]:
    groups = _frame_groups(df)
    notes: list[str] = []
    for f1, f2 in zip(selected[:-1], selected[1:]):
        if f1 not in groups or f2 not in groups:
            continue
        g1, g2 = groups[f1], groups[f2]
        for _, a in g1.iterrows():
            a_box = tuple(float(a[k]) for k in ["x1", "y1", "x2", "y2"])
            best_iou, best_id = 0.0, None
            for _, b in g2.iterrows():
                b_box = tuple(float(b[k]) for k in ["x1", "y1", "x2", "y2"])
                iou = bbox_iou_xyxy(a_box, b_box)
                if iou > best_iou:
                    best_iou, best_id = iou, int(b["track_id"])
            if best_iou >= iou_thr and best_id is not None and best_id != int(a["track_id"]):
                notes.append(
                    f"Frame {f1}->{f2}: box of ID {int(a['track_id'])} overlaps best with ID {best_id} "
                    f"(IoU={best_iou:.2f}), possible ID switch."
                )
    return notes


def _extract_frames(video: Path, selected: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    wanted = set(selected)
    frames: dict[int, np.ndarray] = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            frames[idx] = frame.copy()
            if len(frames) == len(wanted):
                break
        idx += 1
    cap.release()
    return frames


def _make_panel(frames: dict[int, np.ndarray], output_path: Path) -> None:
    if not frames:
        raise RuntimeError("No frames extracted for panel.")
    ordered = [(idx, frames[idx]) for idx in sorted(frames)]
    max_h = max(img.shape[0] for _, img in ordered)
    resized = []
    for idx, img in ordered:
        scale = max_h / img.shape[0]
        w = int(img.shape[1] * scale)
        img = cv2.resize(img, (w, max_h))
        cv2.putText(img, f"frame {idx}", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"frame {idx}", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        resized.append(img)
    panel = np.concatenate(resized, axis=1)
    cv2.imwrite(str(output_path), panel)


def analyze_occlusion(
    tracked_video: str | Path,
    track_csv: str | Path,
    output_dir: str | Path,
    num_frames: int = 4,
) -> dict[str, Any]:
    tracked_video = Path(tracked_video)
    track_csv = Path(track_csv)
    output_dir = ensure_dir(output_dir)
    if not tracked_video.exists():
        raise FileNotFoundError(f"Tracked video not found: {tracked_video}")
    if not track_csv.exists():
        raise FileNotFoundError(f"Track csv not found: {track_csv}")

    df = pd.read_csv(track_csv)
    if df.empty:
        raise RuntimeError("Track csv is empty; run tracking with a lower conf threshold or a clearer video.")

    selected = _select_window(df, num_frames=num_frames)
    frames = _extract_frames(tracked_video, selected)
    panel_path = output_dir / "occlusion_panel.jpg"
    _make_panel(frames, panel_path)

    groups = _frame_groups(df)
    max_iou = max((_max_pair_iou(groups[f]) for f in selected if f in groups), default=0.0)
    id_sets = {f: sorted(groups[f]["track_id"].astype(int).unique().tolist()) for f in selected if f in groups}
    switch_notes = _id_switch_candidates(df, selected)
    density = {f: int(len(groups[f])) for f in selected if f in groups}


    summary = {
        "selected_frames": selected,
        "max_pair_iou": max_iou,
        "panel": str(panel_path),
        "switch_notes": switch_notes,
    }
    print(summary)
    return summary
