"""Datasets and transforms for the young/old face classification assignment.

The training and validation code paths match the starter notebook and the
evaluation script exactly: images are resized to ``IMG_SIZE`` (224) and
normalised with the ImageNet statistics. ``strong`` augmentation is opt-in.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Sequence

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ("young", "old")  # label 0, label 1


def eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    """The evaluation script's transform (resize, tensor, ImageNet normalisation)."""
    return transforms.Compose(
        [transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


def train_transform(img_size: int = IMG_SIZE, augment: str = "starter") -> transforms.Compose:
    """``starter``: the notebook's resize + horizontal flip. ``strong``: adds crop, colour and erasing."""
    if augment == "starter":
        steps = [transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip()]
    elif augment == "strong":
        steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomGrayscale(p=0.1),
        ]
    else:
        raise ValueError(f"unknown augmentation {augment!r}")
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if augment == "strong":
        steps.append(transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)))
    return transforms.Compose(steps)


def read_labels(csv_path: str | os.PathLike) -> dict[str, int]:
    """``image,label[,usage]`` CSV → {filename: label}."""
    with open(csv_path, newline="") as fh:
        return {row["image"]: int(row["label"]) for row in csv.DictReader(fh)}


def train_samples(train_dir: str | os.PathLike) -> list[tuple[str, int]]:
    """(path, label) for ``train/0/*.png`` and ``train/1/*.png``, in the notebook's order."""
    samples = []
    for label in (0, 1):
        cls_dir = os.path.join(train_dir, str(label))
        for fname in sorted(os.listdir(cls_dir)):
            if fname.endswith(".png"):
                samples.append((os.path.join(cls_dir, fname), label))
    return samples


def valid_samples(data_dir: str | os.PathLike) -> list[tuple[str, int]]:
    """(path, label) for the labelled validation images."""
    labels = read_labels(os.path.join(data_dir, "valid_labels.csv"))
    valid_dir = os.path.join(data_dir, "valid")
    paths = {f: os.path.join(valid_dir, f) for f in sorted(labels)}
    return [(path, labels[f]) for f, path in paths.items() if os.path.isfile(path)]


class LabelledImages(Dataset):
    """Images with integer labels; returns ``(tensor, label)`` or ``(tensor, label, index)``."""

    def __init__(self, samples: Sequence[tuple[str, int]], transform=None, with_index: bool = False):
        self.samples = list(samples)
        self.transform = transform
        self.with_index = with_index  # also return the sample index (for per-sample guidance targets)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return (img, label, idx) if self.with_index else (img, label)
