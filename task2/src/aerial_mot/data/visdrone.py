from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
from tqdm import tqdm

from aerial_mot.constants import RAW_TO_YOLO, VISDRONE_URLS, VISDRONE_YOLO_NAMES
from aerial_mot.utils import ensure_dir, save_yaml


def _download(url: str, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() and dst.stat().st_size > 0:
        return

    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("Content-Length", 0))
        with open(dst, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"download {dst.name}",
        ) as bar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                bar.update(len(chunk))


def _safe_extract(zip_path: Path, dst_dir: Path) -> None:
    ensure_dir(dst_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        root = dst_dir.resolve()
        for member in zf.infolist():
            target = (dst_dir / member.filename).resolve()
            if not str(target).startswith(str(root)):
                raise RuntimeError(f"Unsafe path in zip: {member.filename}")
        zf.extractall(dst_dir)


def _find_image_size(image_path: Path) -> tuple[int, int]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    return w, h


def _convert_box(box_xywh: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    x, y, w, h = box_xywh
    img_w, img_h = image_size
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def convert_visdrone_split(split_dir: Path) -> int:
    """Convert one VisDrone2019-DET split to YOLO txt labels.

    VisDrone annotation rows are:
    bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion.
    This converter keeps categories 1..10 and skips ignored-regions/others.
    """
    image_dir = split_dir / "images"
    annotation_dir = split_dir / "annotations"
    label_dir = split_dir / "labels"
    ensure_dir(label_dir)

    if not image_dir.exists() or not annotation_dir.exists():
        raise FileNotFoundError(f"Missing images/annotations under {split_dir}")

    converted = 0
    for ann_path in sorted(annotation_dir.glob("*.txt")):
        image_path = image_dir / f"{ann_path.stem}.jpg"
        if not image_path.exists():
            image_path = image_dir / f"{ann_path.stem}.png"
        if not image_path.exists():
            continue

        img_size = _find_image_size(image_path)
        yolo_lines: list[str] = []
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) < 8:
                    continue
                x, y, w, h = map(float, parts[:4])
                raw_cls = int(float(parts[5]))
                if raw_cls not in RAW_TO_YOLO or w <= 1 or h <= 1:
                    continue
                cls = RAW_TO_YOLO[raw_cls]
                cx, cy, nw, nh = _convert_box((x, y, w, h), img_size)
                # Clip small numerical overflows caused by annotations touching image borders.
                cx, cy, nw, nh = [min(1.0, max(0.0, v)) for v in (cx, cy, nw, nh)]
                if nw <= 0 or nh <= 0:
                    continue
                yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        with open(label_dir / f"{ann_path.stem}.txt", "w", encoding="utf-8") as out:
            out.writelines(yolo_lines)
        converted += 1
    return converted


def prepare_visdrone(
    data_root: str | Path = "./data",
    auto_download: bool = True,
    force_prepare: bool = False,
    include_test_dev: bool = False,
) -> Path:
    data_root = Path(data_root)
    dataset_root = data_root / "VisDrone"
    archive_dir = data_root / "archives"
    ensure_dir(dataset_root)
    ensure_dir(archive_dir)

    required_splits = ["VisDrone2019-DET-train", "VisDrone2019-DET-val"]
    if include_test_dev:
        required_splits.append("VisDrone2019-DET-test-dev")

    for split in required_splits:
        split_dir = dataset_root / split
        if not split_dir.exists():
            if not auto_download:
                raise FileNotFoundError(
                    f"{split_dir} does not exist. Enable auto_download or put VisDrone files under {dataset_root}."
                )
            zip_path = archive_dir / f"{split}.zip"
            _download(VISDRONE_URLS[split], zip_path)
            _safe_extract(zip_path, dataset_root)

        label_dir = split_dir / "labels"
        if force_prepare and label_dir.exists():
            shutil.rmtree(label_dir)
        if not label_dir.exists() or not any(label_dir.glob("*.txt")):
            converted = convert_visdrone_split(split_dir)
            print(f"Converted {converted} annotation files for {split}.")

    yaml_data = {
        "path": str(dataset_root.resolve()),
        "train": "VisDrone2019-DET-train/images",
        "val": "VisDrone2019-DET-val/images",
        "names": {idx: name for idx, name in enumerate(VISDRONE_YOLO_NAMES)},
    }
    if include_test_dev and (dataset_root / "VisDrone2019-DET-test-dev/images").exists():
        yaml_data["test"] = "VisDrone2019-DET-test-dev/images"

    yaml_path = dataset_root / "visdrone.yaml"
    save_yaml(yaml_data, yaml_path)
    return yaml_path
