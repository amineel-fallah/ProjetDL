from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

from src.data_loader import create_cifar10_dataloaders, create_tiny_imagenet_dataloaders
from src.models import get_model
from src.preprocessing import load_preprocessing_config
from src.pruning import (
    apply_global_l1_pruning,
    compute_global_weight_sparsity,
    remove_pruning_reparameterization,
)
from src.train_utils import checkpoint_size_mb, evaluate, measure_inference_latency, train_one_epoch
from src.utils import ensure_dir, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run global unstructured pruning on baseline models.")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "tiny_imagenet"], required=True)
    parser.add_argument("--reference-json", type=str, default="results/baseline_reference.json")
    parser.add_argument("--model", type=str, default=None, help="Optional override for model name.")
    parser.add_argument("--config", type=str, default="configs/preprocessing.json")
    parser.add_argument("--sparsities", type=str, default="0.3,0.5,0.7")
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--step-size", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/pruning")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser.parse_args()


def _normalize_dataset_name(name: str) -> str:
    return name.lower().replace("-", "_")


def _resolve_num_classes(dataset_name: str) -> int:
    if dataset_name == "cifar10":
        return 10
    if dataset_name == "tiny_imagenet":
        return 200
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _parse_sparsities(sparsities: str) -> List[float]:
    values: List[float] = []
    for item in sparsities.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        value = float(stripped)
        if not (0.0 < value < 1.0):
            raise ValueError(f"Each sparsity must be in (0, 1). Invalid value: {value}")
        values.append(value)

    if not values:
        raise ValueError("At least one sparsity must be provided.")
    return values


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


def _load_reference_entry(reference_json: Path, dataset_name: str) -> Dict[str, Any]:
    if not reference_json.exists():
        raise FileNotFoundError(
            f"Reference JSON not found: {reference_json}. "
            "Run freeze_baseline_reference.py first."
        )

    with reference_json.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    selected_runs = payload.get("selected_runs", {})
    if dataset_name not in selected_runs:
        raise ValueError(f"Dataset '{dataset_name}' not found in reference JSON.")
    return selected_runs[dataset_name]


def main() -> None:
    args = parse_args()
    dataset_name = _normalize_dataset_name(args.dataset)
    set_seed(args.seed)

    reference_entry = _load_reference_entry(Path(args.reference_json), dataset_name)
    run_json_path = Path(reference_entry["json_path"])
    checkpoint_path = Path(reference_entry["checkpoint_path"])

    if not run_json_path.exists():
        raise FileNotFoundError(f"Baseline run JSON not found: {run_json_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_path}")

    with run_json_path.open("r", encoding="utf-8") as file:
        baseline_run = json.load(file)

    baseline_args = baseline_run.get("args", {})
    model_name = args.model if args.model is not None else baseline_run["model"]
    image_size = args.image_size if args.image_size is not None else baseline_args.get("image_size")
    batch_size = args.batch_size if args.batch_size is not None else baseline_args.get("batch_size")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    num_classes = _resolve_num_classes(dataset_name)
    sparsities = _parse_sparsities(args.sparsities)

    loaders = _create_dataloaders(
        dataset_name=dataset_name,
        config_path=args.config,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    evaluation_split = "test" if _loader_has_valid_labels(loaders["test"]) else "val"

    baseline_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    baseline_state_dict = baseline_checkpoint["model_state_dict"]

    output_dir = ensure_dir(args.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    runs_dir = ensure_dir(output_dir / "runs")
    csv_path = output_dir / "pruning_results.csv"

    run_prefix = f"{dataset_name}_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    for sparsity in sparsities:
        experiment_start = time.perf_counter()

        model = get_model(model_name, num_classes=num_classes, dataset_name=dataset_name).to(device)
        model.load_state_dict(baseline_state_dict)
        apply_global_l1_pruning(model, sparsity=sparsity)
        sparsity_after_pruning = compute_global_weight_sparsity(model)

        criterion = nn.CrossEntropyLoss()
        optimizer = SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = StepLR(optimizer, step_size=max(1, args.step_size), gamma=args.gamma)

        history: List[Dict[str, float]] = []
        best_val_acc = -1.0
        best_epoch = 0
        best_state_dict: Optional[Dict[str, Any]] = None

        for epoch in range(1, args.fine_tune_epochs + 1):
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

            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]
                best_epoch = epoch
                best_state_dict = copy.deepcopy(model.state_dict())

            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"[sparsity={sparsity:.2f}] epoch {epoch:02d}/{args.fine_tune_epochs} | "
                f"train_acc={train_metrics['acc']:.4f} val_acc={val_metrics['acc']:.4f} "
                f"lr={current_lr:.6f}"
            )

        if best_state_dict is None:
            best_state_dict = copy.deepcopy(model.state_dict())
            best_epoch = 0
            best_val = evaluate(
                model=model,
                loader=loaders["val"],
                criterion=criterion,
                device=device,
                max_batches=args.max_val_batches,
            )
            best_val_acc = best_val["acc"]

        model.load_state_dict(best_state_dict)
        remove_pruning_reparameterization(model)
        final_sparsity = compute_global_weight_sparsity(model)

        eval_metrics = evaluate(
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

        tag = f"s{int(round(sparsity * 100)):02d}"
        checkpoint_out_path = checkpoints_dir / f"{run_prefix}_{tag}_best.pt"
        run_out_path = runs_dir / f"{run_prefix}_{tag}.json"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "dataset": dataset_name,
                "model_name": model_name,
                "baseline_run_name": reference_entry["run_name"],
                "target_sparsity": sparsity,
                "achieved_sparsity": final_sparsity,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "args": vars(args),
            },
            checkpoint_out_path,
        )

        checkpoint_mb = checkpoint_size_mb(str(checkpoint_out_path))
        total_time_sec = time.perf_counter() - experiment_start

        result_payload: Dict[str, Any] = {
            "run_name": f"{run_prefix}_{tag}",
            "method": "pruning",
            "dataset": dataset_name,
            "model": model_name,
            "device": device.type,
            "baseline_run_name": reference_entry["run_name"],
            "baseline_checkpoint_path": reference_entry["checkpoint_path"],
            "target_sparsity": sparsity,
            "sparsity_after_pruning": sparsity_after_pruning,
            "achieved_sparsity": final_sparsity,
            "fine_tune_epochs": args.fine_tune_epochs,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "evaluation_split_used": evaluation_split,
            "eval_loss": eval_metrics["loss"],
            "eval_acc": eval_metrics["acc"],
            "inference_ms_per_image": latency_metrics["ms_per_image"],
            "inference_ms_per_batch": latency_metrics["ms_per_batch"],
            "checkpoint_size_mb": checkpoint_mb,
            "total_experiment_time_sec": total_time_sec,
            "history": history,
            "checkpoint_path": str(checkpoint_out_path),
            "args": vars(args),
        }
        save_json(result_payload, run_out_path)

        csv_row = {
            "run_name": result_payload["run_name"],
            "method": "pruning",
            "dataset": dataset_name,
            "model": model_name,
            "device": device.type,
            "baseline_run_name": reference_entry["run_name"],
            "target_sparsity": round(sparsity, 4),
            "achieved_sparsity": round(final_sparsity, 6),
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 6),
            "evaluation_split_used": evaluation_split,
            "eval_acc": round(eval_metrics["acc"], 6),
            "inference_ms_per_image": round(latency_metrics["ms_per_image"], 6),
            "checkpoint_size_mb": round(checkpoint_mb, 4),
            "total_experiment_time_sec": round(total_time_sec, 3),
            "checkpoint_path": str(checkpoint_out_path),
            "json_path": str(run_out_path),
        }
        _append_results_csv(csv_path, csv_row)

        print(
            f"[sparsity={sparsity:.2f}] done | "
            f"eval_acc={eval_metrics['acc']:.4f} | "
            f"latency_ms_per_image={latency_metrics['ms_per_image']:.4f} | "
            f"sparsity={final_sparsity:.4f}"
        )

    print(f"\nPruning runs completed. Summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
