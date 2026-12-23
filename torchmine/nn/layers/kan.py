"""Kolmogorov–Arnold layers: B-spline, Chebyshev, Legendre and wavelet edge functions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn.layers import _check
from torchmine.nn.layers._bspline import bspline_basis, uniform_grid


class KANLinear(nn.Module):
    """Linear map whose edges are learnable B-splines plus a SiLU base path (Liu et al. 2024)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        base_activation: Callable[[], nn.Module] = nn.SiLU,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
    ) -> None:
        super().__init__()
        _check.positive_int("in_features", in_features)
        _check.positive_int("out_features", out_features)
        _check.positive_int("grid_size", grid_size)
        _check.positive_int("spline_order", spline_order)
        lo, hi = map(float, grid_range)
        if not lo < hi:
            raise ValueError(f"grid_range must be (low, high) with low < high, got {grid_range}")
        self.in_features, self.out_features = in_features, out_features
        self.grid_size, self.spline_order, self.grid_range = grid_size, spline_order, (lo, hi)
        self.register_buffer("grid", uniform_grid(grid_size, spline_order, lo, hi, in_features))
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        self.base_activation = base_activation()
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * scale_base)
        nn.init.normal_(self.spline_weight, std=scale_noise / grid_size)
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * scale_spline)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, range(1, 9), self.in_features, dim=-1)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features)
        base = nn.functional.linear(self.base_activation(x), self.base_weight)
        basis = bspline_basis(x, self.grid.to(x.dtype), self.spline_order)
        w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline = basis.flatten(1) @ w.flatten(1).t()
        return (base + spline).reshape(*shape, self.out_features)

    def regularization_loss(self, l1: float = 1.0, entropy: float = 1.0) -> Tensor:
        """L1 + entropy sparsity penalty on mean |spline coefficient| per edge."""
        mag = self.spline_weight.abs().mean(-1)
        total = mag.sum().clamp_min(1e-12)
        p = mag / total
        return l1 * total + entropy * -(p * (p + 1e-12).log()).sum()

    def extra_repr(self) -> str:
        return (
            f"{self.in_features}, {self.out_features}, grid_size={self.grid_size}, "
            f"spline_order={self.spline_order}, grid_range={self.grid_range}"
        )


class KAN(nn.Sequential):
    """Stack of KANLinear layers, e.g. KAN([2, 8, 1])."""

    def __init__(self, widths: Sequence[int], **kan_kwargs) -> None:
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths needs at least [in, out], got {widths}")
        super().__init__(*(KANLinear(a, b, **kan_kwargs) for a, b in zip(widths, widths[1:])))

    def regularization_loss(self, l1: float = 1.0, entropy: float = 1.0) -> Tensor:
        """Sum of each layer's regularization_loss."""
        return sum(m.regularization_loss(l1, entropy) for m in self)  # type: ignore[return-value]


class _PolyKAN(nn.Module):
    def __init__(self, in_features: int, out_features: int, degree: int = 4) -> None:
        super().__init__()
        _check.positive_int("in_features", in_features)
        _check.positive_int("out_features", out_features)
        _check.positive_int("degree", degree)
        self.in_features, self.out_features, self.degree = in_features, out_features, degree
        self.coeffs = nn.Parameter(torch.empty(in_features, out_features, degree + 1))
        nn.init.normal_(self.coeffs, std=1.0 / (in_features * (degree + 1)))

    def basis(self, x: Tensor) -> list[Tensor]:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, range(1, 9), self.in_features, dim=-1)
        shape = x.shape[:-1]
        x = torch.tanh(x.reshape(-1, self.in_features))
        t = torch.stack(self.basis(x), dim=-1)
        y = torch.einsum("bid,iod->bo", t, self.coeffs.to(t.dtype))
        return y.reshape(*shape, self.out_features)

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, degree={self.degree}"


class ChebyKANLinear(_PolyKAN):
    """KAN layer with Chebyshev polynomial edges on tanh-squashed inputs (SS et al. 2024)."""

    def basis(self, x: Tensor) -> list[Tensor]:
        out = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            out.append(2 * x * out[-1] - out[-2])
        return out[: self.degree + 1]


class LegendreKANLinear(_PolyKAN):
    """KAN layer with Legendre polynomial edges on tanh-squashed inputs."""

    def basis(self, x: Tensor) -> list[Tensor]:
        out = [torch.ones_like(x), x]
        for n in range(1, self.degree):
            out.append(((2 * n + 1) * x * out[-1] - n * out[-2]) / (n + 1))
        return out[: self.degree + 1]


def _mexican_hat(t: Tensor) -> Tensor:
    return (2 / (math.sqrt(3) * math.pi**0.25)) * (t**2 - 1) * torch.exp(-0.5 * t**2)


def _morlet(t: Tensor) -> Tensor:
    return torch.exp(-0.5 * t**2) * torch.cos(5.0 * t)


def _dog(t: Tensor) -> Tensor:
    return -t * torch.exp(-0.5 * t**2)


_WAVELETS = {"mexican_hat": _mexican_hat, "morlet": _morlet, "dog": _dog}


class WavKANLinear(nn.Module):
    """KAN layer with learnable scale/shift wavelet edges plus a SiLU base path (Bozorgasl 2024)."""

    def __init__(self, in_features: int, out_features: int, wavelet: str = "mexican_hat") -> None:
        super().__init__()
        _check.positive_int("in_features", in_features)
        _check.positive_int("out_features", out_features)
        _check.choice("wavelet", wavelet, list(_WAVELETS))
        self.in_features, self.out_features, self.wavelet = in_features, out_features, wavelet
        self.scale = nn.Parameter(torch.ones(out_features, in_features))
        self.translation = nn.Parameter(torch.zeros(out_features, in_features))
        self.wavelet_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.wavelet_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, range(1, 9), self.in_features, dim=-1)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features)
        scale = self.scale.abs().clamp_min(1e-4)
        t = (x.unsqueeze(1) - self.translation) / scale
        wav = (_WAVELETS[self.wavelet](t) * self.wavelet_weight).sum(-1)
        base = nn.functional.linear(nn.functional.silu(x), self.base_weight)
        return (wav + base).reshape(*shape, self.out_features)

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, wavelet={self.wavelet!r}"
