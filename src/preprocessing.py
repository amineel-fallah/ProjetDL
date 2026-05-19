from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CIFAR10_DEFAULT_STATS: Dict[str, list[float]] = {
    "mean": [0.4914, 0.4822, 0.4465],
    "std": [0.2023, 0.1994, 0.2010],
}


TINY_IMAGENET_DEFAULT_STATS: Dict[str, list[float]] = {
    "mean": [0.4802, 0.4481, 0.3975],
    "std": [0.2770, 0.2691, 0.2821],
}


def default_preprocessing_config() -> Dict[str, Any]:
    return {
        "global": {
            "seed": 42,
            "data_root": "data",
        },
        "cifar10": {
            "dataset_dir": "data",
            "image_size": 224,
            "batch_size": 128,
            "num_workers": 4,
            "pin_memory": True,
            "val_size": 5000,
            "augmentation": "light",
            "normalization": CIFAR10_DEFAULT_STATS,
        },
        "tiny_imagenet": {
            "dataset_dir": "data/tiny-imagenet-200",
            "image_size": 224,
            "batch_size": 64,
            "num_workers": 4,
            "pin_memory": True,
            "augmentation": "moderate",
            "normalization": TINY_IMAGENET_DEFAULT_STATS,
        },
    }


def load_preprocessing_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        config = default_preprocessing_config()
        save_preprocessing_config(path, config)
        return config

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_preprocessing_config(config_path: str | Path, config: Dict[str, Any]) -> None:
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)


def get_dataset_stats(
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, list[float]]:
    normalized_name = dataset_name.lower().replace("-", "_")

    if config is not None and normalized_name in config:
        section = config[normalized_name]
        if "normalization" in section:
            return section["normalization"]

    if normalized_name == "cifar10":
        return CIFAR10_DEFAULT_STATS
    if normalized_name in {"tiny_imagenet", "tinyimagenet"}:
        return TINY_IMAGENET_DEFAULT_STATS

    raise ValueError(f"Unsupported dataset for stats: {dataset_name}")


def build_transforms(
    dataset_name: str,
    split: str,
    image_size: int = 224,
    stats: Optional[Dict[str, list[float]]] = None,
    augmentation: str = "light",
) -> transforms.Compose:
    normalized_name = dataset_name.lower().replace("-", "_")
    normalized_split = split.lower()

    if stats is None:
        stats = get_dataset_stats(normalized_name)

    normalize = transforms.Normalize(mean=stats["mean"], std=stats["std"])
    eval_resize = int(image_size * 1.15)

    if normalized_name == "cifar10":
        if normalized_split == "train":
            return _build_cifar_train_transform(image_size, normalize, augmentation)
        return transforms.Compose(
            [
                transforms.Resize(eval_resize),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    if normalized_name in {"tiny_imagenet", "tinyimagenet"}:
        if normalized_split == "train":
            return _build_tiny_train_transform(image_size, normalize, augmentation)
        return transforms.Compose(
            [
                transforms.Resize(eval_resize),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    raise ValueError(f"Unsupported dataset for transforms: {dataset_name}")


def build_tensor_only_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor()])


def compute_channel_stats(
    dataset: Dataset,
    batch_size: int = 256,
    num_workers: int = 4,
    max_batches: Optional[int] = None,
) -> Dict[str, list[float]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    channel_sum = torch.zeros(3)
    channel_squared_sum = torch.zeros(3)
    total_pixels = 0

    for batch_idx, (images, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.float()
        batch_pixels = images.size(0) * images.size(2) * images.size(3)
        total_pixels += batch_pixels

        channel_sum += images.sum(dim=[0, 2, 3])
        channel_squared_sum += (images ** 2).sum(dim=[0, 2, 3])

    if total_pixels == 0:
        raise ValueError("No pixels processed while computing dataset stats.")

    mean = channel_sum / total_pixels
    variance = (channel_squared_sum / total_pixels) - (mean ** 2)
    std = torch.sqrt(torch.clamp(variance, min=1e-12))

    return {
        "mean": [round(value, 4) for value in mean.tolist()],
        "std": [round(value, 4) for value in std.tolist()],
    }


def update_dataset_stats_in_config(
    config_path: str | Path,
    dataset_name: str,
    stats: Dict[str, list[float]],
) -> Dict[str, Any]:
    config = load_preprocessing_config(config_path)
    normalized_name = dataset_name.lower().replace("-", "_")

    if normalized_name not in config:
        raise ValueError(f"Dataset not found in config: {dataset_name}")

    config[normalized_name]["normalization"] = stats
    save_preprocessing_config(config_path, config)
    return config


def _build_cifar_train_transform(
    image_size: int,
    normalize: transforms.Normalize,
    augmentation: str,
) -> transforms.Compose:
    if augmentation not in {"light", "moderate"}:
        augmentation = "light"

    rotation = 10 if augmentation == "light" else 15
    jitter = 0.15 if augmentation == "light" else 0.2

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=rotation),
            transforms.ColorJitter(
                brightness=jitter,
                contrast=jitter,
                saturation=jitter,
                hue=0.03,
            ),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _build_tiny_train_transform(
    image_size: int,
    normalize: transforms.Normalize,
    augmentation: str,
) -> transforms.Compose:
    if augmentation not in {"light", "moderate", "strong"}:
        augmentation = "moderate"

    if augmentation == "light":
        scale = (0.8, 1.0)
        rotation = 8
        jitter = 0.15
        blur_prob = 0.0
    elif augmentation == "strong":
        scale = (0.6, 1.0)
        rotation = 15
        jitter = 0.25
        blur_prob = 0.25
    else:
        scale = (0.7, 1.0)
        rotation = 12
        jitter = 0.2
        blur_prob = 0.15

    ops = [
        transforms.RandomResizedCrop(image_size, scale=scale),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=rotation),
        transforms.ColorJitter(
            brightness=jitter,
            contrast=jitter,
            saturation=jitter,
            hue=0.03,
        ),
    ]

    if blur_prob > 0:
        ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=blur_prob))

    ops.extend([transforms.ToTensor(), normalize])
    return transforms.Compose(ops)
