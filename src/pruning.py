from __future__ import annotations

from typing import Iterable, List, Tuple

import torch.nn as nn
import torch.nn.utils.prune as prune


PrunableParam = Tuple[nn.Module, str]


def iter_prunable_parameters(model: nn.Module) -> Iterable[PrunableParam]:
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield (module, "weight")


def apply_global_l1_pruning(model: nn.Module, sparsity: float) -> None:
    if not (0.0 < sparsity < 1.0):
        raise ValueError(f"sparsity must be in (0, 1), got {sparsity}.")

    parameters_to_prune: List[PrunableParam] = list(iter_prunable_parameters(model))
    if not parameters_to_prune:
        raise ValueError("No prunable parameters found in model.")

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )


def remove_pruning_reparameterization(model: nn.Module) -> None:
    for module, parameter_name in iter_prunable_parameters(model):
        if hasattr(module, f"{parameter_name}_orig"):
            prune.remove(module, parameter_name)


def compute_global_weight_sparsity(model: nn.Module) -> float:
    total_params = 0
    total_zero = 0

    for module, parameter_name in iter_prunable_parameters(model):
        tensor = getattr(module, parameter_name)
        total_params += int(tensor.numel())
        total_zero += int((tensor == 0).sum().item())

    if total_params == 0:
        raise ValueError("No prunable parameters found while computing sparsity.")

    return total_zero / total_params
