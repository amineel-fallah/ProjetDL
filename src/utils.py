from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_json(data: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(input_path: str | Path) -> Dict[str, Any]:
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def dataloader_summary(name: str, dataloaders: Dict[str, Any]) -> Dict[str, Any]:
    summary = {
        "dataset": name,
        "splits": {},
    }
    for split_name, loader in dataloaders.items():
        summary["splits"][split_name] = {
            "num_samples": len(loader.dataset),
            "batch_size": loader.batch_size,
            "num_batches": len(loader),
        }
    return summary


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
