from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

from src.data_loader import create_cifar10_dataloaders, create_tiny_imagenet_dataloaders
from src.models import get_model
from src.preprocessing import load_preprocessing_config
from src.train_utils import checkpoint_size_mb, evaluate, measure_inference_latency, train_one_epoch
from src.utils import ensure_dir, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Week 3 baseline model.")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "tiny_imagenet"], required=True)
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--config", type=str, default="configs/preprocessing.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-subset-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser.parse_args()


def _normalized_dataset_name(name: str) -> str:
    return name.lower().replace("-", "_")


def _resolve_num_classes(dataset_name: str) -> int:
    if dataset_name == "cifar10":
        return 10
    if dataset_name == "tiny_imagenet":
        return 200
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _create_dataloaders(
    dataset_name: str,
    config_path: str,
    image_size: Optional[int],
    batch_size: Optional[int],
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    config = load_preprocessing_config(config_path)
    section = config[dataset_name]

    if image_size is not None:
        section["image_size"] = int(image_size)
    if batch_size is not None:
        section["batch_size"] = int(batch_size)
    section["num_workers"] = int(num_workers)
    section["pin_memory"] = bool(pin_memory)

    if dataset_name == "cifar10":
        return create_cifar10_dataloaders(config)
    return create_tiny_imagenet_dataloaders(config)


def _clone_loader_with_dataset(loader: DataLoader, dataset: torch.utils.data.Dataset, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=loader.batch_size,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        persistent_workers=loader.persistent_workers,
    )


def _apply_train_subset(
    loaders: Dict[str, DataLoader],
    subset_fraction: float,
    seed: int,
) -> Dict[str, DataLoader]:
    if not (0 < subset_fraction <= 1.0):
        raise ValueError("--train-subset-fraction must be in (0, 1].")

    if subset_fraction == 1.0:
        return loaders

    train_dataset = loaders["train"].dataset
    dataset_size = len(train_dataset)
    subset_size = max(1, int(dataset_size * subset_fraction))

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator).tolist()[:subset_size]
    subset_dataset = Subset(train_dataset, indices)

    loaders["train"] = _clone_loader_with_dataset(loaders["train"], subset_dataset, shuffle=True)
    return loaders


def _append_results_csv(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()

    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _loader_has_valid_labels(loader: DataLoader) -> bool:
    _, labels = next(iter(loader))
    return bool((labels >= 0).all().item())


def main() -> None:
    args = parse_args()
    dataset_name = _normalized_dataset_name(args.dataset)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    loaders = _create_dataloaders(
        dataset_name=dataset_name,
        config_path=args.config,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    loaders = _apply_train_subset(loaders, subset_fraction=args.train_subset_fraction, seed=args.seed)

    num_classes = _resolve_num_classes(dataset_name)
    model = get_model(args.model, num_classes=num_classes, dataset_name=dataset_name).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    output_dir = ensure_dir(args.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    runs_dir = ensure_dir(output_dir / "runs")

    run_name = f"{dataset_name}_{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    run_json_path = runs_dir / f"{run_name}.json"
    run_csv_path = output_dir / "baseline_results.csv"

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[Dict[str, float]] = []
    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=args.max_train_batches,
        )
        val_metrics = evaluate(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            max_batches=args.max_val_batches,
        )

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["acc"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
                "train_time_sec": train_metrics["time_sec"],
                "val_time_sec": val_metrics["time_sec"],
            }
        )

        improved = val_metrics["acc"] > best_val_acc
        if improved:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": dataset_name,
                    "model_name": args.model,
                    "epoch": epoch,
                    "val_acc": best_val_acc,
                    "args": vars(args),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if not checkpoint_path.exists():
        raise RuntimeError("No checkpoint was saved during training.")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluation_split = "test" if _loader_has_valid_labels(loaders["test"]) else "val"
    test_metrics = evaluate(
        model=model,
        loader=loaders[evaluation_split],
        criterion=criterion,
        device=device,
        max_batches=args.max_test_batches,
    )
    latency_metrics = measure_inference_latency(
        model=model,
        loader=loaders["test"],
        device=device,
        warmup_batches=2,
        measured_batches=10,
    )

    total_train_time_sec = time.perf_counter() - training_start
    model_size = checkpoint_size_mb(str(checkpoint_path))

    result = {
        "run_name": run_name,
        "dataset": dataset_name,
        "model": args.model,
        "device": device.type,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "evaluation_split_used": evaluation_split,
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "train_subset_fraction": args.train_subset_fraction,
        "total_train_time_sec": total_train_time_sec,
        "inference_ms_per_image": latency_metrics["ms_per_image"],
        "inference_ms_per_batch": latency_metrics["ms_per_batch"],
        "checkpoint_size_mb": model_size,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
        "args": vars(args),
    }

    save_json(result, run_json_path)
    csv_row = {
        "run_name": run_name,
        "dataset": dataset_name,
        "model": args.model,
        "device": device.type,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "evaluation_split_used": evaluation_split,
        "test_acc": round(test_metrics["acc"], 6),
        "inference_ms_per_image": round(latency_metrics["ms_per_image"], 6),
        "checkpoint_size_mb": round(model_size, 4),
        "train_subset_fraction": args.train_subset_fraction,
        "total_train_time_sec": round(total_train_time_sec, 3),
        "checkpoint_path": str(checkpoint_path),
        "json_path": str(run_json_path),
    }
    _append_results_csv(run_csv_path, csv_row)

    print("\nTraining finished.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val acc: {best_val_acc:.4f}")
    print(f"Test acc: {test_metrics['acc']:.4f}")
    print(f"Inference latency (ms/image): {latency_metrics['ms_per_image']:.4f}")
    print(f"Checkpoint size (MB): {model_size:.2f}")
    print(f"Run JSON: {run_json_path}")
    print(f"CSV summary: {run_csv_path}")


if __name__ == "__main__":
    main()
