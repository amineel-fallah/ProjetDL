from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Pareto frontier plots.")
    parser.add_argument("--output-dir", type=str, default="results/pareto")
    parser.add_argument("--baseline-csv", type=str, default="results/baseline_results.csv")
    parser.add_argument("--pruning-csv", type=str, default="results/pruning/pruning_results.csv")
    parser.add_argument("--quantization-csv", type=str, default="results/quantization/quantization_results.csv")
    parser.add_argument(
        "--distillation-csv",
        type=str,
        default="results/distillation_full/distillation_results.csv",
    )
    return parser.parse_args()


def _normalize_dataset(name: str) -> str:
    return name.lower().replace("-", "_")


def _safe_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [dict(row) for row in reader]


def _extract_accuracy(row: Dict[str, str]) -> Optional[float]:
    for key in ("test_acc", "eval_acc", "best_val_acc"):
        value = _safe_float(row.get(key))
        if value is not None:
            return value
    return None


def _extract_size_mb(row: Dict[str, str]) -> Optional[float]:
    return _safe_float(row.get("checkpoint_size_mb"))


def _extract_latency(row: Dict[str, str]) -> Optional[float]:
    return _safe_float(row.get("inference_ms_per_image"))


def _rows_to_points(rows: Iterable[Dict[str, str]], method: str) -> List[Dict[str, object]]:
    points: List[Dict[str, object]] = []
    for row in rows:
        dataset = row.get("dataset")
        if not dataset:
            continue
        acc = _extract_accuracy(row)
        size_mb = _extract_size_mb(row)
        if acc is None or size_mb is None:
            continue
        points.append(
            {
                "dataset": _normalize_dataset(dataset),
                "method": method,
                "accuracy": acc,
                "size_mb": size_mb,
                "latency_ms": _extract_latency(row),
                "run_name": row.get("run_name", ""),
            }
        )
    return points


def collect_points(args: argparse.Namespace) -> List[Dict[str, object]]:
    points: List[Dict[str, object]] = []

    baseline_rows = _read_csv_rows(Path(args.baseline_csv))
    points.extend(_rows_to_points(baseline_rows, "baseline"))

    pruning_rows = _read_csv_rows(Path(args.pruning_csv))
    points.extend(_rows_to_points(pruning_rows, "pruning"))

    quant_rows = _read_csv_rows(Path(args.quantization_csv))
    points.extend(_rows_to_points(quant_rows, "quantization"))

    distill_rows = _read_csv_rows(Path(args.distillation_csv))
    if not distill_rows:
        fallback = Path("results/distillation/distillation_results.csv")
        distill_rows = _read_csv_rows(fallback)
    points.extend(_rows_to_points(distill_rows, "distillation"))

    return points


def pareto_frontier(points: List[Dict[str, object]]) -> List[Dict[str, object]]:
    sorted_points = sorted(points, key=lambda p: float(p["size_mb"]))
    frontier: List[Dict[str, object]] = []
    best_acc = -1.0
    for point in sorted_points:
        acc = float(point["accuracy"])
        if acc > best_acc:
            frontier.append(point)
            best_acc = acc
    return frontier


def plot_pareto(
    dataset: str,
    points: List[Dict[str, object]],
    output_dir: Path,
) -> Path:
    colors = {
        "baseline": "#1f77b4",
        "pruning": "#ff7f0e",
        "quantization": "#2ca02c",
        "distillation": "#d62728",
    }

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for method in sorted({p["method"] for p in points}):
        subset = [p for p in points if p["method"] == method]
        ax.scatter(
            [p["size_mb"] for p in subset],
            [p["accuracy"] for p in subset],
            label=method,
            color=colors.get(method, "#7f7f7f"),
            s=60,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )

    frontier = pareto_frontier(points)
    ax.plot(
        [p["size_mb"] for p in frontier],
        [p["accuracy"] for p in frontier],
        color="#111111",
        linewidth=1.8,
        label="pareto frontier",
    )

    ax.set_title(f"Pareto Frontier - {dataset}")
    ax.set_xlabel("Model size (MB)")
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"pareto_{dataset}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    points = collect_points(args)

    if not points:
        raise RuntimeError("No results found to plot. Check CSV paths.")

    datasets = sorted({p["dataset"] for p in points})
    for dataset in datasets:
        dataset_points = [p for p in points if p["dataset"] == dataset]
        if not dataset_points:
            continue
        output_path = plot_pareto(dataset, dataset_points, output_dir)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
