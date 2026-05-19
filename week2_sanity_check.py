from __future__ import annotations

import copy
from pathlib import Path

from src.data_loader import create_cifar10_dataloaders, create_tiny_imagenet_dataloaders
from src.preprocessing import load_preprocessing_config
from src.utils import dataloader_summary, set_seed


def quick_config(config: dict) -> dict:
    cfg = copy.deepcopy(config)
    cfg["cifar10"]["num_workers"] = 0
    cfg["tiny_imagenet"]["num_workers"] = 0
    return cfg


def describe_first_batch(name: str, loader) -> None:
    images, labels = next(iter(loader))
    print(f"[{name}] batch images shape: {tuple(images.shape)}")
    print(f"[{name}] batch labels shape: {tuple(labels.shape)}")
    print(f"[{name}] image dtype: {images.dtype}")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    config_path = project_root / "configs" / "preprocessing.json"

    config = load_preprocessing_config(config_path)
    config = quick_config(config)

    set_seed(config["global"]["seed"])

    print("Running sanity checks for Week 2 pipeline...")

    cifar_loaders = create_cifar10_dataloaders(config)
    tiny_loaders = create_tiny_imagenet_dataloaders(config)

    print("\nCIFAR-10 summary:")
    print(dataloader_summary("cifar10", cifar_loaders))
    describe_first_batch("cifar10/train", cifar_loaders["train"])

    print("\nTinyImageNet summary:")
    print(dataloader_summary("tiny_imagenet", tiny_loaders))
    describe_first_batch("tiny_imagenet/train", tiny_loaders["train"])

    val_images, val_labels = next(iter(tiny_loaders["val"]))
    test_images, test_labels = next(iter(tiny_loaders["test"]))
    print(f"[tiny_imagenet/val] labels min={int(val_labels.min())}, max={int(val_labels.max())}")
    print(f"[tiny_imagenet/test] unique labels sample={test_labels[:8].tolist()}")
    print(f"[tiny_imagenet/test] images shape: {tuple(test_images.shape)}")

    print("\nSanity check complete.")


if __name__ == "__main__":
    main()
