"""Gated FFN blocks, pointwise and learnable activations not in torch."""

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


_RATIONAL_INIT = {
    "relu": (
        [0.02997, 0.616902, 2.374813, 3.064576, 1.523617, 0.25257],
        [1.191313, 4.405965, 0.91043, 0.348516],
    ),
    "leaky_relu": (
        [0.02967, 0.623555, 2.353183, 3.098032, 1.509722, 0.255317],
        [1.196053, 4.404828, 0.913911, 0.348363],
    ),
    "gelu": (
        [-0.001004, 0.498625, 0.406125, 0.108672, 0.010761, 0.00048],
        [6.8e-05, 0.210399, 0.005032, 0.0],
    ),
    "silu": (
        [-0.000643, 0.503012, 0.25695, 0.262982, 0.104687, 0.013722],
        [0.029669, 0.485616, 0.020156, 0.024131],
    ),
    "tanh": (
        [0.0, 1.02505, 1e-06, 0.610672, 0.0, 0.005515],
        [0.16299, 0.602977, 0.320402, 0.067294],
    ),
    "sigmoid": (
        [0.499999, 0.25003, 0.191155, 0.074663, 0.013692, 0.00102],
        [0.0, 0.382297, 1.3e-05, 0.027381],
    ),
}


class RationalActivation(nn.Module):
    """Learnable safe Padé activation P(x)/Q(x) (PAU, Molina et al. 2020); init fits a known act."""

    def __init__(
        self,
        init: str = "leaky_relu",
        degrees: tuple[int, int] = (5, 4),
        channels: int | None = None,
    ) -> None:
        super().__init__()
        m, n = degrees
        if m < 1 or n < 1:
            raise ValueError(f"degrees must be >= (1, 1), got {degrees}")
        options = ["identity", *_RATIONAL_INIT]
        if init not in options:
            raise ValueError(f"init must be one of {options}, got {init!r}")
        if init != "identity" and tuple(degrees) != (5, 4):
            raise ValueError(f"init={init!r} has fitted coefficients for degrees (5, 4) only")
        if channels is not None and channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if init == "identity":
            p, q = [0.0, 1.0] + [0.0] * (m - 1), [0.0] * n
        else:
            p, q = _RATIONAL_INIT[init]
        rows = channels or 1
        self.init, self.degrees, self.channels = init, (m, n), channels
        self.numerator = nn.Parameter(torch.tensor(p).repeat(rows, 1))
        self.denominator = nn.Parameter(torch.tensor(q).repeat(rows, 1))

    def forward(self, x: Tensor) -> Tensor:
        if self.channels is None:
            return F.rational(x, self.numerator[0], self.denominator[0])
        if x.dim() < 2 or x.shape[1] != self.channels:
            raise ValueError(
                f"RationalActivation was built for {self.channels} channels at dim 1, "
                f"got shape {tuple(x.shape)}"
            )
        return F.rational(x.movedim(1, -1), self.numerator, self.denominator).movedim(-1, 1)

    def extra_repr(self) -> str:
        return f"init={self.init!r}, degrees={self.degrees}, channels={self.channels}"


_SPLINE_BASES: dict[str, Callable[[Tensor], Tensor]] = {
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,
    "relu": torch.nn.functional.relu,
    "tanh": torch.tanh,
    "identity": lambda t: t,
    "zero": torch.zeros_like,
}


class SplineActivation(nn.Module):
    """Trainable activation: fixed base fn + learnable B-spline on x_range, starts equal to base.

    Per-channel along dim 1 when channels is set, else one shared curve.
    """

    def __init__(
        self,
        channels: int | None = None,
        grid_size: int = 8,
        degree: int = 3,
        x_range: tuple[float, float] = (-3.0, 3.0),
        init: str = "silu",
    ) -> None:
        super().__init__()
        from torchmine.nn.layers._bspline import uniform_grid

        if channels is not None and channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if grid_size < 1 or degree < 1:
            raise ValueError(f"grid_size and degree must be >= 1, got {grid_size}, {degree}")
        if init not in _SPLINE_BASES:
            raise ValueError(f"init must be one of {list(_SPLINE_BASES)}, got {init!r}")
        lo, hi = map(float, x_range)
        if not lo < hi:
            raise ValueError(f"x_range must be (low, high) with low < high, got {x_range}")
        self.channels, self.grid_size, self.degree, self.x_range, self.init = (
            channels,
            grid_size,
            degree,
            (lo, hi),
            init,
        )
        rows = channels or 1
        self.register_buffer("grid", uniform_grid(grid_size, degree, lo, hi, rows))
        self.coeffs = nn.Parameter(torch.zeros(rows, grid_size + degree))

    def forward(self, x: Tensor) -> Tensor:
        base = _SPLINE_BASES[self.init](x)
        if self.channels is None:
            out = F.spline_activation(x.unsqueeze(-1), self.coeffs, self.grid, self.degree)
            return base + out.squeeze(-1)
        if x.dim() < 2 or x.shape[1] != self.channels:
            raise ValueError(
                f"SplineActivation was built for {self.channels} channels at dim 1, "
                f"got shape {tuple(x.shape)}"
            )
        xt = x.movedim(1, -1)
        out = F.spline_activation(xt, self.coeffs, self.grid, self.degree)
        return base + out.movedim(-1, 1)

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, grid_size={self.grid_size}, degree={self.degree}, "
            f"x_range={self.x_range}, init={self.init!r}"
        )
