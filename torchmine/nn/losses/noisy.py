"""Noisy-label losses: Symmetric CE, Generalized CE."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class SymmetricCELoss(nn.Module):
    """α·CE + β·reverse-CE (Wang et al. 2019)."""

    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.symmetric_ce_loss(
            logits, targets, self.alpha, self.beta, self.reduction, self.ignore_index
        )


class GeneralizedCELoss(nn.Module):
    """(1 − p_t^q)/q (Zhang & Sabuncu 2018)."""

    def __init__(self, q: float = 0.7, reduction: str = "mean", ignore_index: int = -100) -> None:
        super().__init__()
        self.q = q
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.generalized_ce_loss(logits, targets, self.q, self.reduction, self.ignore_index)
