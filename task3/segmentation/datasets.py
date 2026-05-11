from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF


CLASS_NAMES = ["pet", "background", "boundary"]


@dataclass
class DataConfig:
    data_dir: str = "./data"
    image_size: int = 256
    batch_size: int = 8
    num_workers: int = 4
    val_ratio: float = 0.15
    seed: int = 42


class JointPetTransform:
    """Apply paired transforms to image and segmentation mask."""

    def __init__(self, image_size: int = 256, train: bool = True) -> None:
        self.image_size = image_size
        self.train = train
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.convert("RGB")
        mask = mask.convert("L")

        if self.train and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        image = TF.resize(image, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.NEAREST)

        image_t = TF.to_tensor(image)
        image_t = TF.normalize(image_t, mean=self.mean, std=self.std)

        mask_np = np.array(mask, dtype=np.int64)
        mask_np = np.clip(mask_np, 1, 3) - 1
        mask_t = torch.from_numpy(mask_np).long()
        return image_t, mask_t


class PetSegmentation(Dataset):
    """Oxford-IIIT Pet three-class trimap segmentation dataset wrapper."""

    def __init__(self, root: str | Path, split: str, image_size: int, train: bool, download: bool = True) -> None:
        super().__init__()
        self.base = OxfordIIITPet(
            root=str(root),
            split=split,
            target_types="segmentation",
            download=download,
        )
        self.transform = JointPetTransform(image_size=image_size, train=train)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.base[idx]
        return self.transform(image, mask)


def _set_subset_transform(subset: Subset, transform: Callable) -> Subset:
    subset.dataset.transform = transform
    return subset


def build_loaders(cfg: DataConfig, download: bool = True) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test loaders. Dataset is downloaded to cfg.data_dir if absent."""

    root = Path(cfg.data_dir)
    root.mkdir(parents=True, exist_ok=True)

    full_train = PetSegmentation(root=root, split="trainval", image_size=cfg.image_size, train=True, download=download)
    full_val = PetSegmentation(root=root, split="trainval", image_size=cfg.image_size, train=False, download=False)

    n_total = len(full_train)
    n_val = max(1, int(n_total * cfg.val_ratio))
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(cfg.seed)
    train_subset_indices, val_subset_indices = random_split(range(n_total), [n_train, n_val], generator=generator)

    train_ds = Subset(full_train, train_subset_indices.indices)
    val_ds = Subset(full_val, val_subset_indices.indices)
    test_ds = PetSegmentation(root=root, split="test", image_size=cfg.image_size, train=False, download=download)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
