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
from torch.utils.data import DataLoader

from src.data_loader import create_cifar10_dataloaders, create_tiny_imagenet_dataloaders
from src.models import get_model
from src.preprocessing import load_preprocessing_config
from src.quantization import (
    calibrate_prepared_model,
    convert_fx_model,
    prepare_fx_model,
    resolve_quantization_backend,
)
from src.train_utils import checkpoint_size_mb, evaluate, measure_inference_latency
from src.utils import ensure_dir, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-training quantization (FX graph mode).")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "tiny_imagenet"], required=True)
    parser.add_argument("--reference-json", type=str, default="results/baseline_reference.json")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/preprocessing.json")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", type=str, default="auto", help="fbgemm, qnnpack, or auto")
    parser.add_argument(
        "--mode",
        type=str,
        default="static",
        choices=["static", "dynamic"],
        help="Static (FX) or Dynamic (Linear-only) quantization.",
    )
    parser.add_argument("--calibration-batches", type=int, default=32)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results/quantization")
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
    model_name = args.model if args.model is not None else baseline_run["model"]
    image_size = args.image_size if args.image_size is not None else baseline_args.get("image_size")
    batch_size = args.batch_size if args.batch_size is not None else baseline_args.get("batch_size")

    device = torch.device("cpu")
    pin_memory = False
    num_classes = _resolve_num_classes(dataset_name)

    loaders = _create_dataloaders(
        dataset_name=dataset_name,
        config_path=args.config,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = get_model(model_name, num_classes=num_classes, dataset_name=dataset_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    example_batch = next(iter(loaders["train"]))
    example_inputs = (example_batch[0].to(device),)

    backend = resolve_quantization_backend(args.backend)

    calibration_stats: Dict[str, float] | None = None
    calibration_time_sec = 0.0

    if args.mode == "dynamic":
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
            device=device,
            max_batches=args.calibration_batches,
        )
        quantized_model = convert_fx_model(prepared)
        calibration_time_sec = time.perf_counter() - calibration_start

    criterion = nn.CrossEntropyLoss()
    evaluation_split = "test" if dataset_name == "cifar10" else "val"
    eval_metrics = evaluate(
        model=quantized_model,
        loader=loaders[evaluation_split],
        criterion=criterion,
        device=device,
        max_batches=args.max_test_batches,
    )
    latency_metrics = measure_inference_latency(
        model=quantized_model,
        loader=loaders["test"],
        device=device,
        warmup_batches=2,
        measured_batches=10,
    )

    output_dir = ensure_dir(args.output_dir)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    runs_dir = ensure_dir(output_dir / "runs")
    csv_path = output_dir / "quantization_results.csv"

    run_name = f"{dataset_name}_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_ptq_{args.mode}"
    checkpoint_out_path = checkpoints_dir / f"{run_name}.pt"
    run_out_path = runs_dir / f"{run_name}.json"

    torch.save(
        {
            "model_state_dict": quantized_model.state_dict(),
            "dataset": dataset_name,
            "model_name": model_name,
            "baseline_run_name": reference_entry["run_name"],
            "quantization_backend": backend,
            "quantization_mode": args.mode,
            "calibration_batches": args.calibration_batches,
            "args": vars(args),
        },
        checkpoint_out_path,
    )

    checkpoint_mb = checkpoint_size_mb(str(checkpoint_out_path))

    result_payload: Dict[str, Any] = {
        "run_name": run_name,
        "method": "quantization",
        "dataset": dataset_name,
        "model": model_name,
        "device": device.type,
        "baseline_run_name": reference_entry["run_name"],
        "baseline_checkpoint_path": reference_entry["checkpoint_path"],
        "quantization_backend": backend,
        "quantization_mode": args.mode,
        "calibration_batches": args.calibration_batches,
        "calibration_time_sec": calibration_time_sec,
        "calibration_stats": calibration_stats,
        "evaluation_split_used": evaluation_split,
        "eval_loss": eval_metrics["loss"],
        "eval_acc": eval_metrics["acc"],
        "inference_ms_per_image": latency_metrics["ms_per_image"],
        "inference_ms_per_batch": latency_metrics["ms_per_batch"],
        "checkpoint_size_mb": checkpoint_mb,
        "checkpoint_path": str(checkpoint_out_path),
        "args": vars(args),
    }
    save_json(result_payload, run_out_path)

    csv_row = {
        "run_name": run_name,
        "method": "quantization",
        "dataset": dataset_name,
        "model": model_name,
        "device": device.type,
        "baseline_run_name": reference_entry["run_name"],
        "quantization_backend": backend,
        "quantization_mode": args.mode,
        "calibration_batches": args.calibration_batches,
        "evaluation_split_used": evaluation_split,
        "eval_acc": round(eval_metrics["acc"], 6),
        "inference_ms_per_image": round(latency_metrics["ms_per_image"], 6),
        "checkpoint_size_mb": round(checkpoint_mb, 4),
        "checkpoint_path": str(checkpoint_out_path),
        "json_path": str(run_out_path),
    }
    _append_results_csv(csv_path, csv_row)

    print("\nQuantization finished.")
    print(f"Run name: {run_name}")
    print(f"Eval acc: {eval_metrics['acc']:.4f}")
    print(f"Checkpoint size (MB): {checkpoint_mb:.2f}")
    print(f"CSV summary: {csv_path}")


if __name__ == "__main__":
    main()
