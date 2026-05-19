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

from src.data_loader import create_cifar10_dataloaders
from src.distillation import train_distillation_epoch
from src.models import get_model
from src.preprocessing import load_preprocessing_config
from src.pruning import apply_global_l1_pruning, compute_global_weight_sparsity, remove_pruning_reparameterization
from src.quantization import (
    calibrate_prepared_model,
    convert_fx_model,
    prepare_fx_model,
    resolve_quantization_backend,
)
from src.train_utils import (
    checkpoint_size_mb,
    evaluate,
    measure_inference_latency,
    train_one_epoch,
)

from src.utils import ensure_dir, save_json, set_seed



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run advanced compression pipeline: pruning -> distillation -> quantization (CIFAR-10)."
    )
    parser.add_argument("--dataset", type=str, choices=["cifar10"], default="cifar10")
    parser.add_argument("--reference-json", type=str, default="results/baseline_reference.json")
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument("--student-model", type=str, default="mobilenet_v2")
    parser.add_argument("--config", type=str, default="configs/preprocessing.json")
    parser.add_argument("--sparsity", type=float, default=0.3)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="step",
        choices=["step", "onecycle"],
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--quant-backend", type=str, default="auto")
    parser.add_argument("--quant-mode", type=str, default="static", choices=["static", "dynamic"])
    parser.add_argument("--calibration-batches", type=int, default=32)
    parser.add_argument("--output-dir", type=str, default="results/advanced")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser.parse_args()



def _normalize_dataset_name(name: str) -> str:
    return name.lower().replace("-", "_")



def _resolve_num_classes(dataset_name: str) -> int:
    if dataset_name == "cifar10":
        return 10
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

    return create_cifar10_dataloaders(config)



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



def _load_teacher_checkpoint(
    dataset_name: str,
    args: argparse.Namespace,
    device: torch.device,
    num_classes: int,
) -> tuple[nn.Module, Dict[str, Any]]:
    reference_entry = _load_reference_entry(Path(args.reference_json), dataset_name)
    run_json_path = Path(reference_entry["json_path"])
    checkpoint_path = Path(reference_entry["checkpoint_path"])

    if not run_json_path.exists():
        raise FileNotFoundError(f"Baseline run JSON not found: {run_json_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_path}")

    with run_json_path.open("r", encoding="utf-8") as file:
        baseline_run = json.load(file)

    teacher_model_name = args.teacher_model if args.teacher_model is not None else baseline_run["model"]
    teacher = get_model(teacher_model_name, num_classes=num_classes, dataset_name=dataset_name).to(device)
    
    # Robust loading for CPU/GPU cross-loading
    checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher = teacher.to(device)

    teacher.eval()

    metadata = {
        "teacher_model": teacher_model_name,
        "teacher_run_name": reference_entry["run_name"],
        "teacher_checkpoint_path": str(checkpoint_path),
        "baseline_args": baseline_run.get("args", {}),
    }
    return teacher, metadata



def _prune_teacher(
    teacher: nn.Module,
    sparsity: float,
) -> Dict[str, float]:
    apply_global_l1_pruning(teacher, sparsity=sparsity)
    sparsity_after_pruning = compute_global_weight_sparsity(teacher)
    remove_pruning_reparameterization(teacher)
    final_sparsity = compute_global_weight_sparsity(teacher)
    return {
        "target_sparsity": sparsity,
        "sparsity_after_pruning": sparsity_after_pruning,
        "achieved_sparsity": final_sparsity,
    }



def _fine_tune_teacher(
    teacher: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    step_size: int,
    gamma: float,
    max_train_batches: Optional[int],
    max_val_batches: Optional[int],
) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        teacher.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = StepLR(optimizer, step_size=max(1, step_size), gamma=gamma)

    best_val_acc = -1.0
    best_epoch = 0
    best_state_dict: Optional[Dict[str, Any]] = None
    history: list[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=teacher,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=max_train_batches,
        )
        val_metrics = evaluate(
            model=teacher,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            max_batches=max_val_batches,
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
            best_state_dict = {k: v.cpu() for k, v in teacher.state_dict().items()}

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(
            f"[teacher ft] epoch {epoch:02d}/{epochs} | "
            f"train_acc={train_metrics['acc']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"lr={current_lr:.6f}"
        )

    if best_state_dict is not None:
        teacher.load_state_dict(best_state_dict)

    eval_metrics = evaluate(
        model=teacher,
        loader=loaders["test"],
        criterion=criterion,
        device=device,
        max_batches=max_val_batches,
    )

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "eval_acc": eval_metrics["acc"],
        "history": history,
    }



def _train_student_distillation(
    teacher: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    dataset_name: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    num_classes = _resolve_num_classes(dataset_name)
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

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[Dict[str, float]] = []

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
            best_state_dict = {k: v.cpu() for k, v in student.state_dict().items()}
        else:
            epochs_without_improvement += 1

        if not scheduler_step_per_batch:
            scheduler.step()

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"[student kd] epoch {epoch:02d}/{args.epochs} | "
            f"train_acc={train_metrics['acc']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"lr={current_lr:.6f}"
        )

        if epochs_without_improvement >= args.patience:
            print(f"[student kd] Early stopping triggered at epoch {epoch}.")
            break

    student.load_state_dict(best_state_dict)

    evaluation_split = "test"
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

    return {
        "student": student,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": test_metrics["acc"],
        "test_loss": test_metrics["loss"],
        "history": history,
        "inference_ms_per_image": latency_metrics["ms_per_image"],
        "inference_ms_per_batch": latency_metrics["ms_per_batch"],
    }



def _quantize_student(
    student: nn.Module,
    loaders: Dict[str, DataLoader],
    backend: str,
    mode: str,
    calibration_batches: int,
    device: torch.device,
) -> Dict[str, Any]:
    model = student.to("cpu")
    model.eval()

    example_batch = next(iter(loaders["train"]))
    example_inputs = (example_batch[0].to("cpu"),)

    calibration_stats: Dict[str, float] | None = None
    calibration_time_sec = 0.0

    if mode == "dynamic":
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8,
        )
    else:
        prepared = prepare_fx_model(model, example_inputs, backend)
        calibration_start = time.perf_counter()
        calibration_stats = calibrate_prepared_model(
            prepared,
            loader=loaders["train"],
            device=torch.device("cpu"),
            max_batches=calibration_batches,
        )
        quantized_model = convert_fx_model(prepared)
        calibration_time_sec = time.perf_counter() - calibration_start

    criterion = nn.CrossEntropyLoss()
    eval_metrics = evaluate(
        model=quantized_model,
        loader=loaders["test"],
        criterion=criterion,
        device=torch.device("cpu"),
        max_batches=None,
    )
    latency_metrics = measure_inference_latency(
        model=quantized_model,
        loader=loaders["test"],
        device=torch.device("cpu"),
        warmup_batches=2,
        measured_batches=10,
    )

    return {
        "quantized_model": quantized_model,
        "eval_acc": eval_metrics["acc"],
        "eval_loss": eval_metrics["loss"],
        "inference_ms_per_image": latency_metrics["ms_per_image"],
        "inference_ms_per_batch": latency_metrics["ms_per_batch"],
        "calibration_stats": calibration_stats,
        "calibration_time_sec": calibration_time_sec,
    }



def main() -> None:
    args = parse_args()
    dataset_name = _normalize_dataset_name(args.dataset)
    if dataset_name != "cifar10":
        raise ValueError("This script currently supports only CIFAR-10.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    reference_entry = _load_reference_entry(Path(args.reference_json), dataset_name)
    baseline_run_json = Path(reference_entry["json_path"])
    with baseline_run_json.open("r", encoding="utf-8") as file:
        baseline_run = json.load(file)
    baseline_args = baseline_run.get("args", {})

    image_size = args.image_size if args.image_size is not None else baseline_args.get("image_size")
    batch_size = args.batch_size if args.batch_size is not None else baseline_args.get("batch_size")

    loaders = _create_dataloaders(
        dataset_name=dataset_name,
        config_path=args.config,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    num_classes = _resolve_num_classes(dataset_name)
    teacher, teacher_meta = _load_teacher_checkpoint(
        dataset_name=dataset_name,
        args=args,
        device=device,
        num_classes=num_classes,
    )

    pipeline_start = time.perf_counter()

    pruning_stats = _prune_teacher(teacher, sparsity=args.sparsity)
    fine_tune_stats: Dict[str, Any] | None = None
    if args.fine_tune_epochs > 0:
        fine_tune_stats = _fine_tune_teacher(
            teacher=teacher,
            loaders=loaders,
            device=device,
            epochs=args.fine_tune_epochs,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            step_size=args.step_size,
            gamma=args.gamma,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
        )

    student_stats = _train_student_distillation(
        teacher=teacher,
        loaders=loaders,
        device=device,
        dataset_name=dataset_name,
        args=args,
    )

    backend = resolve_quantization_backend(args.quant_backend)
    quant_stats = _quantize_student(
        student=student_stats["student"],
        loaders=loaders,
        backend=backend,
        mode=args.quant_mode,
        calibration_batches=args.calibration_batches,
        device=device,
    )

    output_dir = ensure_dir(args.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    runs_dir = ensure_dir(output_dir / "runs")
    csv_path = output_dir / "advanced_results.csv"

    run_name = (
        f"{dataset_name}_{args.student_model}_from_pruned_{teacher_meta['teacher_model']}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    student_checkpoint_path = checkpoints_dir / f"{run_name}_student_best.pt"
    quant_checkpoint_path = checkpoints_dir / f"{run_name}_quantized.pt"
    run_out_path = runs_dir / f"{run_name}.json"

    torch.save(
        {
            "model_state_dict": student_stats["student"].state_dict(),
            "dataset": dataset_name,
            "student_model": args.student_model,
            "teacher_model": teacher_meta["teacher_model"],
            "teacher_run_name": teacher_meta["teacher_run_name"],
            "epoch": student_stats["best_epoch"],
            "val_acc": student_stats["best_val_acc"],
            "args": vars(args),
        },
        student_checkpoint_path,
    )

    torch.save(
        {
            "model_state_dict": quant_stats["quantized_model"].state_dict(),
            "dataset": dataset_name,
            "student_model": args.student_model,
            "teacher_model": teacher_meta["teacher_model"],
            "teacher_run_name": teacher_meta["teacher_run_name"],
            "quantization_backend": backend,
            "quantization_mode": args.quant_mode,
            "calibration_batches": args.calibration_batches,
            "args": vars(args),
        },
        quant_checkpoint_path,
    )

    total_time_sec = time.perf_counter() - pipeline_start

    student_size_mb = checkpoint_size_mb(str(student_checkpoint_path))
    quant_size_mb = checkpoint_size_mb(str(quant_checkpoint_path))

    result_payload: Dict[str, Any] = {
        "run_name": run_name,
        "method": "advanced_pipeline",
        "dataset": dataset_name,
        "teacher_model": teacher_meta["teacher_model"],
        "teacher_run_name": teacher_meta["teacher_run_name"],
        "student_model": args.student_model,
        "device": device.type,
        "pruning": pruning_stats,
        "teacher_fine_tune": fine_tune_stats,
        "distillation": {
            "best_epoch": student_stats["best_epoch"],
            "best_val_acc": student_stats["best_val_acc"],
            "test_acc": student_stats["test_acc"],
            "test_loss": student_stats["test_loss"],
            "temperature": args.temperature,
            "alpha": args.alpha,
            "scheduler": args.scheduler,
            "history": student_stats["history"],
            "inference_ms_per_image": student_stats["inference_ms_per_image"],
            "inference_ms_per_batch": student_stats["inference_ms_per_batch"],
        },
        "quantization": {
            "backend": backend,
            "mode": args.quant_mode,
            "calibration_batches": args.calibration_batches,
            "calibration_stats": quant_stats["calibration_stats"],
            "calibration_time_sec": quant_stats["calibration_time_sec"],
            "eval_acc": quant_stats["eval_acc"],
            "eval_loss": quant_stats["eval_loss"],
            "inference_ms_per_image": quant_stats["inference_ms_per_image"],
            "inference_ms_per_batch": quant_stats["inference_ms_per_batch"],
        },
        "student_checkpoint_path": str(student_checkpoint_path),
        "student_checkpoint_size_mb": student_size_mb,
        "quant_checkpoint_path": str(quant_checkpoint_path),
        "quant_checkpoint_size_mb": quant_size_mb,
        "total_pipeline_time_sec": total_time_sec,
        "args": vars(args),
    }

    save_json(result_payload, run_out_path)

    csv_row = {
        "run_name": run_name,
        "method": "advanced_pipeline",
        "dataset": dataset_name,
        "teacher_model": teacher_meta["teacher_model"],
        "teacher_run_name": teacher_meta["teacher_run_name"],
        "student_model": args.student_model,
        "device": device.type,
        "target_sparsity": pruning_stats["target_sparsity"],
        "achieved_sparsity": pruning_stats["achieved_sparsity"],
        "distill_best_epoch": student_stats["best_epoch"],
        "distill_best_val_acc": round(student_stats["best_val_acc"], 6),
        "distill_test_acc": round(student_stats["test_acc"], 6),
        "quant_backend": backend,
        "quant_mode": args.quant_mode,
        "quant_eval_acc": round(quant_stats["eval_acc"], 6),
        "student_checkpoint_size_mb": round(student_size_mb, 4),
        "quant_checkpoint_size_mb": round(quant_size_mb, 4),
        "student_checkpoint_path": str(student_checkpoint_path),
        "quant_checkpoint_path": str(quant_checkpoint_path),
        "json_path": str(run_out_path),
    }
    _append_results_csv(csv_path, csv_row)

    print("\nAdvanced pipeline finished.")
    print(f"Run name: {run_name}")
    print(f"Distill best val acc: {student_stats['best_val_acc']:.4f}")
    print(f"Distill test acc: {student_stats['test_acc']:.4f}")
    print(f"Quantized eval acc: {quant_stats['eval_acc']:.4f}")
    print(f"Student checkpoint size (MB): {student_size_mb:.2f}")
    print(f"Quantized checkpoint size (MB): {quant_size_mb:.2f}")
    print(f"CSV summary: {csv_path}")


if __name__ == "__main__":
    main()

