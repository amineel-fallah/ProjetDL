from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    alpha: float,
    criterion: nn.Module,
) -> torch.Tensor:
    hard_loss = criterion(student_logits, labels)
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    )
    soft_loss = soft_loss * (temperature * temperature)
    return alpha * hard_loss + (1.0 - alpha) * soft_loss


def _compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> int:
    predictions = logits.argmax(dim=1)
    return int((predictions == labels).sum().item())


def train_distillation_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float,
    alpha: float,
    scheduler: Optional[Any] = None,
    scheduler_step_per_batch: bool = False,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    student.train()
    teacher.eval()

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
        student_logits = student(images)
        with torch.no_grad():
            teacher_logits = teacher(images)

        loss = distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            temperature=temperature,
            alpha=alpha,
            criterion=criterion,
        )
        loss.backward()
        optimizer.step()
        if scheduler is not None and scheduler_step_per_batch:
            scheduler.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        running_correct += _compute_accuracy(student_logits, labels)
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
