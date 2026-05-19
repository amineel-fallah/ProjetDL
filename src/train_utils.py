from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> int:
    predictions = logits.argmax(dim=1)
    return int((predictions == labels).sum().item())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_examples = 0

    start_time = time.perf_counter()
    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        running_correct += _compute_accuracy(logits, labels)
        running_examples += batch_size

    elapsed = time.perf_counter() - start_time
    if running_examples == 0:
        raise ValueError("No training batches were processed.")

    return {
        "loss": running_loss / running_examples,
        "acc": running_correct / running_examples,
        "num_examples": float(running_examples),
        "time_sec": elapsed,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_examples = 0

    start_time = time.perf_counter()
    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        running_correct += _compute_accuracy(logits, labels)
        running_examples += batch_size

    elapsed = time.perf_counter() - start_time
    if running_examples == 0:
        raise ValueError("No evaluation batches were processed.")

    return {
        "loss": running_loss / running_examples,
        "acc": running_correct / running_examples,
        "num_examples": float(running_examples),
        "time_sec": elapsed,
    }


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup_batches: int = 3,
    measured_batches: int = 20,
) -> Dict[str, float]:
    model.eval()
    timed_batches = 0
    total_time_sec = 0.0
    total_images = 0

    for batch_idx, (images, _) in enumerate(loader):
        if timed_batches >= measured_batches:
            break

        images = images.to(device, non_blocking=True)
        _sync_if_cuda(device)
        start = time.perf_counter()
        _ = model(images)
        _sync_if_cuda(device)
        elapsed = time.perf_counter() - start

        if batch_idx >= warmup_batches:
            timed_batches += 1
            total_time_sec += elapsed
            total_images += int(images.size(0))

    if timed_batches == 0 or total_images == 0:
        raise ValueError("Not enough batches to measure inference latency.")

    return {
        "ms_per_batch": (total_time_sec / timed_batches) * 1000.0,
        "ms_per_image": (total_time_sec / total_images) * 1000.0,
        "timed_batches": float(timed_batches),
        "timed_images": float(total_images),
    }


def checkpoint_size_mb(checkpoint_path: str) -> float:
    return float(os.path.getsize(checkpoint_path)) / (1024.0 * 1024.0)
