"""Gated FFN blocks and pointwise activations not in torch."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn import functional as F


class _GatedFFN(nn.Module):
    gate: Callable[[Tensor, Tensor], Tensor]

    def __init__(
        self, dim_in: int, dim_hidden: int, dim_out: int | None = None, bias: bool = False
    ) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim_in, 2 * dim_hidden, bias=bias)
        self.w3 = nn.Linear(dim_hidden, dim_out or dim_in, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(type(self).gate(a, b))


class SwiGLU(_GatedFFN):
    """W3(SiLU(xW1) ⊙ xW2) (Shazeer 2020)."""

    gate = staticmethod(F.swiglu)


class GeGLU(_GatedFFN):
    """W3(GELU(xW1) ⊙ xW2)."""

    gate = staticmethod(F.geglu)


class ReGLU(_GatedFFN):
    """W3(ReLU(xW1) ⊙ xW2)."""

    gate = staticmethod(F.reglu)


class SquaredReLU(nn.Module):
    """relu(x)² (So et al. 2021)."""

    def forward(self, x: Tensor) -> Tensor:
        return F.squared_relu(x)


class StarReLU(nn.Module):
    """s·relu(x)² + b with optionally learnable scalars (Yu et al. 2022)."""

    def __init__(
        self, scale: float = 0.8944, bias: float = -0.4472, learnable: bool = True
    ) -> None:
        super().__init__()
        s, b = torch.tensor(scale), torch.tensor(bias)
        if learnable:
            self.scale, self.bias = nn.Parameter(s), nn.Parameter(b)
        else:
            self.register_buffer("scale", s)
            self.register_buffer("bias", b)

    def forward(self, x: Tensor) -> Tensor:
        return F.star_relu(x, self.scale, self.bias)


class Snake(nn.Module):
    """x + sin²(αx)/α with per-channel α (Liu et al. 2020). Input (N, C, ...)."""

    def __init__(self, channels: int, alpha: float = 1.0, learnable: bool = True) -> None:
        super().__init__()
        a = torch.full((channels,), float(alpha))
        if learnable:
            self.alpha = nn.Parameter(a)
        else:
            self.register_buffer("alpha", a)

    def forward(self, x: Tensor) -> Tensor:
        return F.snake(x, self.alpha)
