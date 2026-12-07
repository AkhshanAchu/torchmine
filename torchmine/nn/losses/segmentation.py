"""Segmentation losses: Dice, Tversky, FocalTversky, Lovász-Softmax, DiceCE."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class DiceLoss(nn.Module):
    """1 − Dice. (N,C,H,W) logits + (N,H,W) long, or (N,1,H,W) + float targets."""

    def __init__(
        self,
        smooth: float = 1.0,
        multiclass: bool = True,
        ignore_index: int | None = None,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.multiclass = multiclass
        self.ignore_index = ignore_index
        self.from_logits = from_logits
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.dice_loss(
            logits, targets, self.smooth, self.from_logits, self.ignore_index, self.reduction
        )


class TverskyLoss(nn.Module):
    """1 − TP/(TP + αFP + βFN). α=β=0.5 is Dice; raise β to penalize misses."""

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0,
        ignore_index: int | None = None,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth
        self.ignore_index = ignore_index
        self.from_logits = from_logits
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.tversky_loss(
            logits,
            targets,
            self.alpha,
            self.beta,
            self.smooth,
            self.from_logits,
            self.ignore_index,
            self.reduction,
        )


class FocalTverskyLoss(nn.Module):
    """(1 − Tversky)^γ."""

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.75,
        smooth: float = 1.0,
        ignore_index: int | None = None,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
        self.ignore_index = ignore_index
        self.from_logits = from_logits
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.focal_tversky_loss(
            logits,
            targets,
            self.alpha,
            self.beta,
            self.gamma,
            self.smooth,
            self.from_logits,
            self.ignore_index,
            self.reduction,
        )


class LovaszSoftmaxLoss(nn.Module):
    """Lovász-Softmax, a direct IoU surrogate. (N,C,H,W) logits + (N,H,W) long."""

    def __init__(
        self,
        classes: str = "present",
        ignore_index: int | None = None,
        from_logits: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.classes = classes
        self.ignore_index = ignore_index
        self.from_logits = from_logits
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.lovasz_softmax_loss(
            logits, targets, self.classes, self.ignore_index, self.from_logits, self.reduction
        )


class DiceCELoss(nn.Module):
    """dice_weight·Dice + (1 − dice_weight)·CE."""

    def __init__(
        self, dice_weight: float = 0.5, smooth: float = 1.0, ignore_index: int | None = None
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.dice_ce_loss(logits, targets, self.dice_weight, self.smooth, self.ignore_index)
