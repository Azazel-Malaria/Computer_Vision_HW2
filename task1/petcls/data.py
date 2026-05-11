from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def build_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def _split_indices(n: int, val_ratio: float, seed: int) -> Tuple[list[int], list[int]]:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator).tolist()
    val_size = int(round(n * val_ratio))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return train_indices, val_indices


def get_dataloaders(
    data_dir: str = "./data",
    img_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Oxford-IIIT Pet classification dataloaders.

    If the dataset does not exist under `data_dir`, torchvision automatically downloads
    it into that directory. The official `trainval` split is split again into train/val,
    while the official `test` split is kept for the final test.
    """
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    train_tf, eval_tf = build_transforms(img_size)

    trainval_train_tf = datasets.OxfordIIITPet(
        root=str(data_root),
        split="trainval",
        target_types="category",
        transform=train_tf,
        download=True,
    )
    trainval_eval_tf = datasets.OxfordIIITPet(
        root=str(data_root),
        split="trainval",
        target_types="category",
        transform=eval_tf,
        download=True,
    )
    test_set = datasets.OxfordIIITPet(
        root=str(data_root),
        split="test",
        target_types="category",
        transform=eval_tf,
        download=True,
    )

    train_indices, val_indices = _split_indices(len(trainval_train_tf), val_ratio, seed)
    train_set = Subset(trainval_train_tf, train_indices)
    val_set = Subset(trainval_eval_tf, val_indices)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    meta = {
        "num_classes": len(trainval_train_tf.classes),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
    }
    return train_loader, val_loader, test_loader, meta
