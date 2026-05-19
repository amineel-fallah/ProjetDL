from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR, StepLR
from torch.utils.data import DataLoader

from src.data_loader import create_cifar10_dataloaders, create_tiny_imagenet_dataloaders
from src.distillation import train_distillation_epoch
from src.models import get_model
from src.preprocessing import load_preprocessing_config
from src.train_utils import checkpoint_size_mb, evaluate, measure_inference_latency
from src.utils import ensure_dir, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run knowledge distillation training.")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "tiny_imagenet"], required=True)
    parser.add_argument("--reference-json", type=str, default="results/baseline_reference.json")
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument("--student-model", type=str, default="mobilenet_v2")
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="step",
        choices=["step", "onecycle"],
    )
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="results/distillation")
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


def _append_results_csv(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()

    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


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
    teacher_model_name = args.teacher_model if args.teacher_model is not None else baseline_run["model"]
    image_size = args.image_size if args.image_size is not None else baseline_args.get("image_size")
    batch_size = args.batch_size if args.batch_size is not None else baseline_args.get("batch_size")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    num_classes = _resolve_num_classes(dataset_name)

    loaders = _create_dataloaders(
        dataset_name=dataset_name,
        config_path=args.config,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    teacher = get_model(teacher_model_name, num_classes=num_classes, dataset_name=dataset_name).to(device)
    teacher_checkpoint = torch.load(checkpoint_path, map_location=device)
    teacher.load_state_dict(teacher_checkpoint["model_state_dict"])
    teacher.eval()

    student = get_model(args.student_model, num_classes=num_classes, dataset_name=dataset_name).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        student.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler_step_per_batch = False
    if args.scheduler == "onecycle":
        steps_per_epoch = len(loaders["train"])
        scheduler = OneCycleLR(
            optimizer,
            max_lr=args.lr,
            epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.2,
            div_factor=10.0,
            final_div_factor=100.0,
        )
        scheduler_step_per_batch = True
    else:
        scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    output_dir = ensure_dir(args.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    runs_dir = ensure_dir(output_dir / "runs")
    csv_path = output_dir / "distillation_results.csv"

    run_name = (
        f"{dataset_name}_{args.student_model}_from_{teacher_model_name}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    checkpoint_out_path = checkpoints_dir / f"{run_name}_best.pt"
    run_out_path = runs_dir / f"{run_name}.json"

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[Dict[str, float]] = []
    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_distillation_epoch(
            student=student,
            teacher=teacher,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            temperature=args.temperature,
            alpha=args.alpha,
            scheduler=scheduler,
            scheduler_step_per_batch=scheduler_step_per_batch,
            max_batches=args.max_train_batches,
        )
        val_metrics = evaluate(
            model=student,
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
                    "model_state_dict": student.state_dict(),
                    "dataset": dataset_name,
                    "student_model": args.student_model,
                    "teacher_model": teacher_model_name,
                    "teacher_run_name": reference_entry["run_name"],
                    "epoch": epoch,
                    "val_acc": best_val_acc,
                    "args": vars(args),
                },
                checkpoint_out_path,
            )
        else:
            epochs_without_improvement += 1

        if not scheduler_step_per_batch:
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

    if not checkpoint_out_path.exists():
        raise RuntimeError("No checkpoint was saved during distillation training.")

    student_checkpoint = torch.load(checkpoint_out_path, map_location=device)
    student.load_state_dict(student_checkpoint["model_state_dict"])

    evaluation_split = "test" if dataset_name == "cifar10" else "val"
    test_metrics = evaluate(
        model=student,
        loader=loaders[evaluation_split],
        criterion=criterion,
        device=device,
        max_batches=args.max_test_batches,
    )
    latency_metrics = measure_inference_latency(
        model=student,
        loader=loaders["test"],
        device=device,
        warmup_batches=2,
        measured_batches=10,
    )

    total_train_time_sec = time.perf_counter() - training_start
    model_size = checkpoint_size_mb(str(checkpoint_out_path))

    result_payload: Dict[str, Any] = {
        "run_name": run_name,
        "method": "distillation",
        "dataset": dataset_name,
        "student_model": args.student_model,
        "teacher_model": teacher_model_name,
        "teacher_run_name": reference_entry["run_name"],
        "device": device.type,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "evaluation_split_used": evaluation_split,
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "temperature": args.temperature,
        "alpha": args.alpha,
        "scheduler": args.scheduler,
        "total_train_time_sec": total_train_time_sec,
        "inference_ms_per_image": latency_metrics["ms_per_image"],
        "inference_ms_per_batch": latency_metrics["ms_per_batch"],
        "checkpoint_size_mb": model_size,
        "checkpoint_path": str(checkpoint_out_path),
        "history": history,
        "args": vars(args),
    }
    save_json(result_payload, run_out_path)

    csv_row = {
        "run_name": run_name,
        "method": "distillation",
        "dataset": dataset_name,
        "student_model": args.student_model,
        "teacher_model": teacher_model_name,
        "teacher_run_name": reference_entry["run_name"],
        "device": device.type,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "evaluation_split_used": evaluation_split,
        "test_acc": round(test_metrics["acc"], 6),
        "temperature": args.temperature,
        "alpha": args.alpha,
        "scheduler": args.scheduler,
        "inference_ms_per_image": round(latency_metrics["ms_per_image"], 6),
        "checkpoint_size_mb": round(model_size, 4),
        "checkpoint_path": str(checkpoint_out_path),
        "json_path": str(run_out_path),
    }
    _append_results_csv(csv_path, csv_row)

    print("\nDistillation finished.")
    print(f"Run name: {run_name}")
    print(f"Best val acc: {best_val_acc:.4f}")
    print(f"Test acc: {test_metrics['acc']:.4f}")
    print(f"Checkpoint size (MB): {model_size:.2f}")
    print(f"CSV summary: {csv_path}")


if __name__ == "__main__":
    main()
