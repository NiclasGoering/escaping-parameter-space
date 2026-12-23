"""Training and evaluation helpers shared by the experiments."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


def cross_entropy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(x), y)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] = cross_entropy,
    amp_dtype: torch.dtype | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    """One pass over ``loader``. Mixed precision is used on GPUs when ``amp_dtype`` is given."""
    use_amp = amp_dtype is not None and device.type == "cuda"
    model.train()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss = loss_fn(model, x, y)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        predictions = model(x.to(device, non_blocking=True)).argmax(dim=1)
        correct += (predictions == y.to(device, non_blocking=True)).sum().item()
        total += len(y)
    return correct / total


@torch.no_grad()
def extract(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the model once over ``loader`` and return (representations, predictions, labels).

    The representation is captured as the input of ``model.readout``: the last hidden activations of
    an FFNN, the globally pooled features of a ResNet, the normalised class token of a ViT.
    """
    captured = []
    handle = model.readout.register_forward_pre_hook(lambda _module, args: captured.append(args[0].float()))
    predictions, labels = [], []
    model.eval()
    try:
        for x, y in loader:
            predictions.append(model(x.to(device, non_blocking=True)).argmax(dim=1))
            labels.append(y.to(device, non_blocking=True))
    finally:
        handle.remove()
    return torch.cat(captured), torch.cat(predictions), torch.cat(labels)


def error_rate(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of positions where two label vectors differ."""
    return (a != b).float().mean().item()


def write_json(path: Path, payload: Any) -> None:
    """Write via a temporary file, so an interrupted run never leaves a truncated result behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())
