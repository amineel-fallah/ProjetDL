from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10, ImageFolder

from .preprocessing import build_transforms, load_preprocessing_config


class TransformSubset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        indices: list[int],
        transform: Optional[Any] = None,
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, target = self.dataset[self.indices[idx]]
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class TinyImageNetValTestDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        transform: Optional[Any] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.transform = transform

        if not self.dataset_root.exists():
            raise FileNotFoundError(f"TinyImageNet root not found: {self.dataset_root}")

        self.class_to_idx = class_to_idx if class_to_idx is not None else self._build_class_to_idx()
        self.samples = self._build_samples()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, target = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target

    def _build_class_to_idx(self) -> Dict[str, int]:
        wnids_path = self.dataset_root / "wnids.txt"
        if not wnids_path.exists():
            raise FileNotFoundError(f"wnids.txt not found: {wnids_path}")

        with wnids_path.open("r", encoding="utf-8") as file:
            class_ids = [line.strip() for line in file if line.strip()]

        return {class_id: idx for idx, class_id in enumerate(class_ids)}

    def _build_samples(self) -> list[tuple[Path, int]]:
        normalized_split = self.split.lower()

        if normalized_split == "val":
            return self._build_val_samples()
        if normalized_split == "test":
            return self._build_test_samples()

        raise ValueError(f"Unsupported split for TinyImageNet custom dataset: {self.split}")

    def _build_val_samples(self) -> list[tuple[Path, int]]:
        images_dir = self.dataset_root / "val" / "images"
        annotation_file = self.dataset_root / "val" / "val_annotations.txt"

        if not images_dir.exists():
            raise FileNotFoundError(f"TinyImageNet val images folder not found: {images_dir}")
        if not annotation_file.exists():
            raise FileNotFoundError(f"TinyImageNet val annotation file not found: {annotation_file}")

        samples: list[tuple[Path, int]] = []
        with annotation_file.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                image_name, class_id = parts[0], parts[1]
                if class_id not in self.class_to_idx:
                    continue
                image_path = images_dir / image_name
                if image_path.exists():
                    samples.append((image_path, self.class_to_idx[class_id]))

        return samples

    def _build_test_samples(self) -> list[tuple[Path, int]]:
        images_dir = self.dataset_root / "test" / "images"
        if not images_dir.exists():
            raise FileNotFoundError(f"TinyImageNet test images folder not found: {images_dir}")

        valid_extensions = {".jpeg", ".jpg", ".png"}
        image_paths = [
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in valid_extensions
        ]
        image_paths.sort()

        return [(path, -1) for path in image_paths]


def create_cifar10_dataloaders(
    config: Dict[str, Any],
) -> Dict[str, DataLoader]:
    section = config["cifar10"]
    global_section = config.get("global", {})

    dataset_dir = Path(section["dataset_dir"])
    val_size = int(section.get("val_size", 5000))
    image_size = int(section.get("image_size", 224))
    batch_size = int(section.get("batch_size", 128))
    num_workers = int(section.get("num_workers", 4))
    pin_memory = bool(section.get("pin_memory", True))
    augmentation = str(section.get("augmentation", "light"))
    stats = section["normalization"]
    seed = int(global_section.get("seed", 42))

    train_transform = build_transforms(
        dataset_name="cifar10",
        split="train",
        image_size=image_size,
        stats=stats,
        augmentation=augmentation,
    )
    eval_transform = build_transforms(
        dataset_name="cifar10",
        split="val",
        image_size=image_size,
        stats=stats,
    )

    full_train = CIFAR10(root=str(dataset_dir), train=True, download=False, transform=None)
    full_test = CIFAR10(root=str(dataset_dir), train=False, download=False, transform=None)

    if val_size <= 0 or val_size >= len(full_train):
        raise ValueError(
            f"Invalid CIFAR-10 val_size={val_size}. Must be in [1, {len(full_train) - 1}]"
        )

    generator = torch.Generator().manual_seed(seed)
    shuffled_indices = torch.randperm(len(full_train), generator=generator).tolist()
    train_indices = shuffled_indices[:-val_size]
    val_indices = shuffled_indices[-val_size:]

    train_dataset = TransformSubset(full_train, train_indices, transform=train_transform)
    val_dataset = TransformSubset(full_train, val_indices, transform=eval_transform)
    test_dataset = TransformSubset(full_test, list(range(len(full_test))), transform=eval_transform)

    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def create_tiny_imagenet_dataloaders(
    config: Dict[str, Any],
) -> Dict[str, DataLoader]:
    section = config["tiny_imagenet"]

    dataset_dir = Path(section["dataset_dir"])
    image_size = int(section.get("image_size", 224))
    batch_size = int(section.get("batch_size", 64))
    num_workers = int(section.get("num_workers", 4))
    pin_memory = bool(section.get("pin_memory", True))
    augmentation = str(section.get("augmentation", "moderate"))
    stats = section["normalization"]

    train_transform = build_transforms(
        dataset_name="tiny_imagenet",
        split="train",
        image_size=image_size,
        stats=stats,
        augmentation=augmentation,
    )
    eval_transform = build_transforms(
        dataset_name="tiny_imagenet",
        split="val",
        image_size=image_size,
        stats=stats,
    )

    train_root = dataset_dir / "train"
    if not train_root.exists():
        raise FileNotFoundError(f"TinyImageNet train folder not found: {train_root}")

    train_dataset = ImageFolder(root=str(train_root), transform=train_transform)
    class_to_idx = train_dataset.class_to_idx
    val_dataset = TinyImageNetValTestDataset(
        dataset_root=dataset_dir,
        split="val",
        transform=eval_transform,
        class_to_idx=class_to_idx,
    )
    test_dataset = TinyImageNetValTestDataset(
        dataset_root=dataset_dir,
        split="test",
        transform=eval_transform,
        class_to_idx=class_to_idx,
    )

    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def get_dataloaders(
    dataset_name: str,
    config_path: str | Path = "configs/preprocessing.json",
) -> Dict[str, DataLoader]:
    config = load_preprocessing_config(config_path)
    normalized_name = dataset_name.lower().replace("-", "_")

    if normalized_name == "cifar10":
        return create_cifar10_dataloaders(config)
    if normalized_name in {"tiny_imagenet", "tinyimagenet"}:
        return create_tiny_imagenet_dataloaders(config)

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_dataset_sizes(
    dataset_name: str,
    config_path: str | Path = "configs/preprocessing.json",
) -> Dict[str, int]:
    loaders = get_dataloaders(dataset_name, config_path)
    return {
        split: len(loader.dataset)
        for split, loader in loaders.items()
    }
