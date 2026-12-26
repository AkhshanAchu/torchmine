"""Dynamic Snake Convolution: a 1-D kernel whose taps bend along a learned, continuous path."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def snake_offsets(raw: Tensor) -> Tensor:
    """Cumulative tap shifts (N, K, H, W) from per-tap offsets; the center tap stays fixed."""
    c = raw.shape[1] // 2
    right = raw[:, c + 1 :].cumsum(dim=1)
    left = raw[:, :c].flip(1).cumsum(dim=1).flip(1)
    return torch.cat([left, torch.zeros_like(raw[:, :1]), right], dim=1)


class DynamicSnakeConv2d(nn.Module):
    """Snake-shaped conv for thin tubular structures (DSCNet, Qi et al. ICCV 2023).

    `morph="x"` chains the K taps horizontally (each tap shifted vertically by a cumulative offset),
    `"y"` vertically. With zero offsets it equals a plain 1×K (or K×1) conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        morph: str = "x",
        extend_scope: float = 1.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.choice("morph", morph, ["x", "y"])
        _check.positive("extend_scope", extend_scope)
        if kernel_size < 3:
            raise ValueError(f"kernel_size must be >= 3 for a snake to bend, got {kernel_size}")
        self.in_channels, self.out_channels, self.kernel_size = (
            in_channels,
            out_channels,
            kernel_size,
        )
        self.morph, self.extend_scope = morph, extend_scope
        self.offset_conv = nn.Conv2d(in_channels, kernel_size, 3, padding=1)
        self.offset_bn = nn.BatchNorm2d(kernel_size)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def offsets(self, x: Tensor) -> Tensor:
        """Cumulative per-tap shifts (N, K, H, W) in pixels, perpendicular to the chain."""
        raw = torch.tanh(self.offset_bn(self.offset_conv(x))) * self.extend_scope
        return snake_offsets(raw)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        n, c, h, w = x.shape
        k = self.kernel_size
        shift = self.offsets(x).to(x.dtype)
        along = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
        ys = torch.arange(h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
        xs = torch.arange(w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
        if self.morph == "x":
            px = xs + along.view(1, k, 1, 1)
            py = ys + shift
        else:
            py = ys + along.view(1, k, 1, 1)
            px = xs + shift
        px, py = px.expand(n, k, h, w), py.expand(n, k, h, w)
        grid = torch.stack([(2 * px + 1) / w - 1, (2 * py + 1) / h - 1], dim=-1)
        sampled = F.grid_sample(
            x,
            grid.reshape(n, k * h, w, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).view(n, c, k, h, w)
        out = torch.einsum("ock,nckhw->nohw", self.weight.to(x.dtype), sampled)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype).view(1, -1, 1, 1)
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"morph={self.morph!r}, extend_scope={self.extend_scope}"
        )


class DynamicSnakeBlock(nn.Module):
    """DSCNet fusion block: 3×3 conv, snake-x and snake-y branches, concatenated, fused by 1×1."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 9, extend_scope: float = 1.0
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        self.in_channels = in_channels
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.snake_x = DynamicSnakeConv2d(in_channels, out_channels, kernel_size, "x", extend_scope)
        self.snake_y = DynamicSnakeConv2d(in_channels, out_channels, kernel_size, "y", extend_scope)
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * out_channels, out_channels, 1, bias=False),
            nn.GroupNorm(math.gcd(out_channels, 8), out_channels),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        return self.fuse(torch.cat([self.conv(x), self.snake_x(x), self.snake_y(x)], dim=1))
