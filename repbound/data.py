"""Datasets, normalisation and loaders."""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# Datasets are downloaded here on first use.
DATA_ROOT = os.environ.get("REPBOUND_DATA", "data")


class DatasetInfo(NamedTuple):
    cls: type
    mean: tuple[float, ...]
    std: tuple[float, ...]
    in_channels: int
    image_size: int
    num_classes: int


DATASETS = {
    "mnist": DatasetInfo(datasets.MNIST, (0.1307,), (0.3081,), 1, 28, 10),
    "cifar10": DatasetInfo(
        datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 3, 32, 10
    ),
    "cifar100": DatasetInfo(
        datasets.CIFAR100, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 3, 32, 100
    ),
}


def load_dataset(name: str, *, train: bool, augment: bool = False) -> Dataset:
    """One split of MNIST, CIFAR-10 or CIFAR-100, normalised per channel.

    ``augment`` adds the usual random crop (4 pixels of padding) and horizontal flip.
    """
    info = DATASETS[name]
    steps = [transforms.ToTensor(), transforms.Normalize(info.mean, info.std)]
    if augment:
        steps = [transforms.RandomCrop(info.image_size, padding=4), transforms.RandomHorizontalFlip(), *steps]
    return info.cls(DATA_ROOT, train=train, download=True, transform=transforms.Compose(steps))


def make_loader(dataset: Dataset, batch_size: int, *, shuffle: bool = False, num_workers: int = 4) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
