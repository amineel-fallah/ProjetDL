from __future__ import annotations

import torch.nn as nn
from torchvision import models


def _build_resnet18(num_classes: int, dataset_name: str) -> nn.Module:
    model = models.resnet18(weights=None)

    if dataset_name == "cifar10":
        model.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        model.maxpool = nn.Identity()

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _build_mobilenet_v2(num_classes: int) -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def get_model(model_name: str, num_classes: int, dataset_name: str) -> nn.Module:
    normalized_model = model_name.lower().replace("-", "_")
    normalized_dataset = dataset_name.lower().replace("-", "_")

    if normalized_dataset not in {"cifar10", "tiny_imagenet", "tinyimagenet"}:
        raise ValueError(f"Unsupported dataset for model construction: {dataset_name}")

    if normalized_model == "resnet18":
        dataset_alias = "tiny_imagenet" if normalized_dataset == "tinyimagenet" else normalized_dataset
        return _build_resnet18(num_classes=num_classes, dataset_name=dataset_alias)

    if normalized_model == "mobilenet_v2":
        return _build_mobilenet_v2(num_classes=num_classes)

    raise ValueError(f"Unsupported model: {model_name}")
