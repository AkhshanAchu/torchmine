"""Classification losses for imbalance: Focal, ClassBalanced, LDAM, Poly-1, Asymmetric."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class FocalLoss(nn.Module):
    """Focal loss. multiclass: (N,C,*) + (N,*) long; binary/multilabel: same-shape float targets."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | Tensor | list | None = None,
        reduction: str = "mean",
        ignore_index: int = -100,
        task: str = "multiclass",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.task = task
        if isinstance(alpha, (list, tuple)):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        if isinstance(alpha, Tensor):
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = alpha

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.focal_loss(
            logits, targets, self.gamma, self.alpha, self.reduction, self.ignore_index, self.task
        )


class ClassBalancedLoss(nn.Module):
    """Effective-number class weights (Cui et al. 2019) over focal, CE or BCE."""

    def __init__(
        self,
        samples_per_class: list | Tensor,
        beta: float = 0.999,
        base: str = "focal",
        gamma: float = 2.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "samples_per_class", torch.as_tensor(samples_per_class, dtype=torch.float32)
        )
        self.beta = beta
        self.base = base
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.class_balanced_loss(
            logits,
            targets,
            self.samples_per_class,
            self.beta,
            self.base,
            self.gamma,
            self.reduction,
            self.ignore_index,
        )


class LDAMLoss(nn.Module):
    """Label-distribution-aware margin loss (Cao et al. 2019)."""

    def __init__(
        self,
        samples_per_class: list | Tensor,
        max_m: float = 0.5,
        s: float = 30.0,
        weight: Tensor | None = None,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.register_buffer("margins", F.ldam_margins(samples_per_class, max_m))
        self.register_buffer("weight", weight.float() if weight is not None else None)
        self.s = s
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.ldam_loss(
            logits, targets, self.margins, self.s, self.weight, self.reduction, self.ignore_index
        )


class PolyLoss(nn.Module):
    """Poly-1: CE + ε(1 − p_t) (Leng et al. 2022). ε=0 is CE."""

    def __init__(
        self,
        epsilon: float = 1.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.poly1_loss(
            logits, targets, self.epsilon, self.label_smoothing, self.reduction, self.ignore_index
        )


class AsymmetricLoss(nn.Module):
    """ASL for multi-label (Ridnik et al. 2021): logits (N,C), targets {0,1} (N,C)."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.asymmetric_loss(
            logits, targets, self.gamma_neg, self.gamma_pos, self.clip, self.reduction
        )
