# src/utils/metrics.py
from __future__ import annotations

import torch


@torch.no_grad()
def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.view(-1)
    target = target.view(-1)
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


@torch.no_grad()
def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.view(-1)
    target = target.view(-1)
    return torch.mean(torch.abs(pred - target)).item()
