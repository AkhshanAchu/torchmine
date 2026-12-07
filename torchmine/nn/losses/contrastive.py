"""Contrastive losses: SupCon, InfoNCE, SigLIP-style sigmoid."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class SupConLoss(nn.Module):
    """Supervised contrastive loss. features (N, views, D), labels (N,) or None."""

    def __init__(self, temperature: float = 0.07, reduction: str = "mean") -> None:
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        return F.supcon_loss(features, labels, self.temperature, self.reduction)


class InfoNCELoss(nn.Module):
    """InfoNCE over aligned pairs a[i] ↔ b[i], (N, D) each."""

    def __init__(
        self, temperature: float = 0.07, symmetric: bool = True, reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.symmetric = symmetric
        self.reduction = reduction

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return F.info_nce_loss(a, b, self.temperature, self.symmetric, self.reduction)


class SigmoidContrastiveLoss(nn.Module):
    """SigLIP pairwise sigmoid loss with learnable log-temperature `t` and bias `b`."""

    def __init__(
        self, t_init: float = math.log(10), b_init: float = -10.0, reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.t = nn.Parameter(torch.tensor(float(t_init)))
        self.b = nn.Parameter(torch.tensor(float(b_init)))
        self.reduction = reduction

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return F.sigmoid_contrastive_loss(a, b, self.t, self.b, self.reduction)
