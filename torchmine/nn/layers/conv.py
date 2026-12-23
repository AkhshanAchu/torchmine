"""Efficient and structured 2-D convolutions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check

OctaveInput = Union[Tensor, tuple[Tensor, Tensor]]


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise k×k conv followed by pointwise 1×1 conv (Chollet 2017)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            dilation * (kernel_size // 2),
            dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.depthwise.in_channels)
        return self.pointwise(self.depthwise(x))


class WSConv2d(nn.Conv2d):
    """Conv2d with per-filter zero-mean, unit-variance weights (Qiao et al. 2019)."""

    def __init__(self, *args, eps: float = 1e-5, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _check.positive("eps", eps)
        self.eps = eps

    def standardized_weight(self) -> Tensor:
        """The weight actually used in forward."""
        w = self.weight
        var, mean = torch.var_mean(w, dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (w - mean) * torch.rsqrt(var + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        return self._conv_forward(x, self.standardized_weight(), self.bias)


class MixConv2d(nn.Module):
    """Depthwise conv with channels split across several kernel sizes (Tan & Le 2019)."""

    def __init__(
        self, channels: int, kernel_sizes: Sequence[int] = (3, 5, 7), stride: int = 1
    ) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        sizes = list(kernel_sizes)
        if not sizes or len(sizes) > channels:
            raise ValueError(
                f"need 1..{channels} kernel sizes for {channels} channels, got {sizes}"
            )
        for k in sizes:
            _check.odd("kernel_sizes[i]", k)
        splits = [channels // len(sizes)] * len(sizes)
        splits[0] += channels - sum(splits)
        self.channels, self.splits = channels, splits
        self.convs = nn.ModuleList(
            nn.Conv2d(c, c, k, stride, k // 2, groups=c, bias=False) for c, k in zip(splits, sizes)
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        parts = x.split(self.splits, dim=1)
        return torch.cat([conv(p) for conv, p in zip(self.convs, parts)], dim=1)


class LargeKernelConv2d(nn.Module):
    """Large depthwise kernel decomposed into dw + dilated dw + 1×1 (VAN, Guo et al. 2022)."""

    def __init__(
        self, channels: int, kernel_size: int = 21, dilation: int = 3, attention: bool = True
    ) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("dilation", dilation)
        if kernel_size < 2 * dilation + 1:
            raise ValueError(f"kernel_size must be >= 2*dilation+1, got {kernel_size}, {dilation}")
        k_local = 2 * dilation - 1
        k_dil = math.ceil(kernel_size / dilation)
        k_dil += 1 - k_dil % 2
        self.channels, self.attention = channels, attention
        self.local = nn.Conv2d(channels, channels, k_local, padding=k_local // 2, groups=channels)
        self.dilated = nn.Conv2d(
            channels,
            channels,
            k_dil,
            padding=dilation * (k_dil // 2),
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        a = self.pointwise(self.dilated(self.local(x)))
        return x * a if self.attention else a


class GhostConv2d(nn.Module):
    """Primary conv for a few maps, cheap depthwise ops for the rest (GhostNet, Han 2020)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.odd("dw_size", dw_size)
        if ratio < 2:
            raise ValueError(f"ratio must be >= 2, got {ratio}")
        self.in_channels, self.out_channels = in_channels, out_channels
        init = math.ceil(out_channels / ratio)
        cheap = init * (ratio - 1)
        act: type[nn.Module] = nn.ReLU if relu else nn.Identity
        self.primary = nn.Sequential(
            nn.Conv2d(in_channels, init, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init),
            act(),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init, cheap, dw_size, 1, dw_size // 2, groups=init, bias=False),
            nn.BatchNorm2d(cheap),
            act(),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], dim=1)[:, : self.out_channels]


class PartialConv2d(nn.Module):
    """Conv on the first channels/n_div channels, the rest pass through (FasterNet, 2023)."""

    def __init__(self, channels: int, n_div: int = 4, kernel_size: int = 3) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("n_div", n_div)
        _check.odd("kernel_size", kernel_size)
        if n_div > channels:
            raise ValueError(f"n_div={n_div} leaves no channels to convolve out of {channels}")
        self.channels = channels
        self.conv_channels = channels // n_div
        c = self.conv_channels
        self.conv = nn.Conv2d(c, c, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        a, b = x.split([self.conv_channels, self.channels - self.conv_channels], dim=1)
        return torch.cat([self.conv(a), b], dim=1)


class OctaveConv2d(nn.Module):
    """Conv over high- and half-resolution low-frequency maps (Chen et al. 2019).

    Takes a tensor when alpha_in == 0, else (high, low); returns a tensor when alpha_out == 0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        alpha_in: float = 0.5,
        alpha_out: float = 0.5,
        stride: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.in_range("alpha_in", alpha_in, 0.0, 1.0)
        _check.in_range("alpha_out", alpha_out, 0.0, 1.0)
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")
        lo_in, lo_out = int(alpha_in * in_channels), int(alpha_out * out_channels)
        hi_in, hi_out = in_channels - lo_in, out_channels - lo_out
        self.in_split, self.out_split, self.stride = (hi_in, lo_in), (hi_out, lo_out), stride
        p = kernel_size // 2

        def conv(i: int, o: int) -> nn.Module | None:
            return nn.Conv2d(i, o, kernel_size, padding=p, bias=bias) if i and o else None

        self.h2h, self.h2l = conv(hi_in, hi_out), conv(hi_in, lo_out)
        self.l2h, self.l2l = conv(lo_in, hi_out), conv(lo_in, lo_out)

    def forward(self, x: OctaveInput) -> OctaveInput:
        hi_in, lo_in = self.in_split
        if lo_in:
            if not (isinstance(x, (tuple, list)) and len(x) == 2):
                raise ValueError("OctaveConv2d with alpha_in > 0 expects a (high, low) tuple")
            xh, xl = x
            _check.expect_input(self, xl, 4, lo_in)
        else:
            xh, xl = (x[0] if isinstance(x, (tuple, list)) else x), None
        _check.expect_input(self, xh, 4, hi_in)
        if min(xh.shape[-2:]) < 2 * self.stride and (self.h2l is not None or self.stride == 2):
            raise ValueError(f"OctaveConv2d needs H, W >= {2 * self.stride}, got {tuple(xh.shape)}")
        if self.stride == 2:
            xh = F.avg_pool2d(xh, 2)
            xl = F.avg_pool2d(xl, 2) if xl is not None else None
        yh = self.h2h(xh) if self.h2h is not None else None
        yl = self.h2l(F.avg_pool2d(xh, 2)) if self.h2l is not None else None
        if xl is not None:
            if self.l2h is not None:
                up = F.interpolate(self.l2h(xl), size=xh.shape[-2:], mode="nearest")
                yh = up if yh is None else yh + up
            if self.l2l is not None:
                yl = self.l2l(xl) if yl is None else yl + self.l2l(xl)
        if self.out_split[1] == 0:
            return yh
        return yh, yl
