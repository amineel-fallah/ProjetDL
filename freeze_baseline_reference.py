from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze best baseline runs per dataset.")
    parser.add_argument("--input-csv", type=str, default="results/baseline_results.csv")
    parser.add_argument("--output-json", type=str, default="results/baseline_reference.json")
    return parser.parse_args()


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Unable to parse float value '{value}'.") from exc


def _normalize_dataset(name: str) -> str:
    return name.lower().replace("-", "_")


def load_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Baseline CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = [dict(row) for row in reader]

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    return rows


def select_best_rows(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    best_by_dataset: Dict[str, Dict[str, str]] = {}

    for row in rows:
        if "dataset" not in row or "best_val_acc" not in row:
            raise ValueError("CSV must contain at least 'dataset' and 'best_val_acc' columns.")

        dataset = _normalize_dataset(row["dataset"])
        score = _parse_float(row["best_val_acc"])

        current = best_by_dataset.get(dataset)
        if current is None or score > _parse_float(current["best_val_acc"]):
            best_by_dataset[dataset] = row

    return best_by_dataset


def build_reference_payload(
    source_csv: Path,
    selected_rows: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "source_csv": str(source_csv),
        "selected_runs": {},
    }

    for dataset, row in selected_rows.items():
        entry: Dict[str, Any] = {
            "run_name": row["run_name"],
            "dataset": dataset,
            "model": row["model"],
            "device": row.get("device"),
            "best_epoch": int(float(row["best_epoch"])),
            "best_val_acc": _parse_float(row["best_val_acc"]),
            "test_acc": _parse_float(row["test_acc"]),
            "inference_ms_per_image": _parse_float(row["inference_ms_per_image"]),
            "checkpoint_size_mb": _parse_float(row["checkpoint_size_mb"]),
            "train_subset_fraction": _parse_float(row["train_subset_fraction"]),
            "total_train_time_sec": _parse_float(row["total_train_time_sec"]),
            "checkpoint_path": row["checkpoint_path"],
            "json_path": row["json_path"],
        }
        if "evaluation_split_used" in row:
            entry["evaluation_split_used"] = row["evaluation_split_used"]

        payload["selected_runs"][dataset] = entry

    return payload


def main() -> None:
    args = parse_args()
    source_csv = Path(args.input_csv)
    output_json = Path(args.output_json)

    rows = load_rows(source_csv)
    selected_rows = select_best_rows(rows)
    payload = build_reference_payload(source_csv, selected_rows)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    print(f"Saved baseline reference: {output_json}")
    for dataset, entry in payload["selected_runs"].items():
        print(
            f"- {dataset}: run={entry['run_name']} "
            f"val_acc={entry['best_val_acc']:.4f} "
            f"test_acc={entry['test_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
