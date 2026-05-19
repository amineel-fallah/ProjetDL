from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.ao.quantization import QConfigMapping, get_default_qconfig, get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx


def resolve_quantization_backend(backend: str | None) -> str:
    supported = torch.backends.quantized.supported_engines
    if backend is None or backend == "auto":
        if "fbgemm" in supported:
            return "fbgemm"
        if "qnnpack" in supported:
            return "qnnpack"
        raise RuntimeError(
            f"No supported quantization backend found. Supported engines: {supported}"
        )

    if backend not in supported:
        raise ValueError(
            f"Quantization backend '{backend}' not supported. Supported: {supported}"
        )
    return backend


def build_qconfig_mapping(backend: str) -> QConfigMapping:
    try:
        return get_default_qconfig_mapping(backend)
    except Exception:
        return QConfigMapping().set_global(get_default_qconfig(backend))


def prepare_fx_model(
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    backend: str,
) -> nn.Module:
    torch.backends.quantized.engine = backend
    qconfig_mapping = build_qconfig_mapping(backend)
    return prepare_fx(model, qconfig_mapping, example_inputs)




@torch.no_grad()
def calibrate_prepared_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> Dict[str, float]:
    model.eval()
    batches = 0
    images_seen = 0

    for batch_idx, (images, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        _ = model(images)
        batches += 1
        images_seen += int(images.size(0))

    if batches == 0:
        raise ValueError("No batches processed during quantization calibration.")

    return {"batches": float(batches), "images": float(images_seen)}


def convert_fx_model(model: nn.Module) -> nn.Module:
    return convert_fx(model)
