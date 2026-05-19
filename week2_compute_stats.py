from __future__ import annotations

import argparse
from pathlib import Path

from torchvision.datasets import CIFAR10, ImageFolder

from src.preprocessing import (
    build_tensor_only_transform,
    compute_channel_stats,
    load_preprocessing_config,
    update_dataset_stats_in_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute and save dataset normalization stats.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/preprocessing.json",
        help="Path to preprocessing config JSON.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches used for stats estimation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size used while computing stats.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loader workers used for stats.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_preprocessing_config(config_path)

    cifar_root = Path(config["cifar10"]["dataset_dir"])
    tiny_root = Path(config["tiny_imagenet"]["dataset_dir"])

    print("Computing CIFAR-10 channel stats...")
    cifar_train = CIFAR10(
        root=str(cifar_root),
        train=True,
        download=False,
        transform=build_tensor_only_transform(),
    )
    cifar_stats = compute_channel_stats(
        cifar_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
    )
    print(f"CIFAR-10 stats: {cifar_stats}")

    print("Computing TinyImageNet channel stats...")
    tiny_train = ImageFolder(
        root=str(tiny_root / "train"),
        transform=build_tensor_only_transform(),
    )
    tiny_stats = compute_channel_stats(
        tiny_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
    )
    print(f"TinyImageNet stats: {tiny_stats}")

    update_dataset_stats_in_config(config_path, "cifar10", cifar_stats)
    update_dataset_stats_in_config(config_path, "tiny_imagenet", tiny_stats)
    print(f"Updated stats in {config_path}")


if __name__ == "__main__":
    main()
