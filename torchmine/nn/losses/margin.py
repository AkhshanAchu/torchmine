"""Margin heads for embedding classification: ArcFace, CosFace."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class _MarginHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, s: float, m: float) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, num_classes={self.num_classes}, s={self.s}, "
            f"m={self.m}"
        )


class ArcFace(_MarginHead):
    """Returns logits s·cos(θ + m) for the target class; feed to CrossEntropyLoss.
    Call with labels=None at inference for plain scaled cosine logits."""

    def __init__(self, in_features: int, num_classes: int, s: float = 64.0, m: float = 0.5) -> None:
        super().__init__(in_features, num_classes, s, m)

    def forward(self, embeddings: Tensor, labels: Tensor | None = None) -> Tensor:
        return F.arcface_logits(embeddings, self.weight, labels, self.s, self.m)


class CosFace(_MarginHead):
    """Returns logits s·(cos θ − m) for the target class; feed to CrossEntropyLoss."""

    def __init__(
        self, in_features: int, num_classes: int, s: float = 64.0, m: float = 0.35
    ) -> None:
        super().__init__(in_features, num_classes, s, m)

    def forward(self, embeddings: Tensor, labels: Tensor | None = None) -> Tensor:
        return F.cosface_logits(embeddings, self.weight, labels, self.s, self.m)
