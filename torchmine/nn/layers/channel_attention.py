"""Lightweight attention gates for (N, C, H, W) feature maps; all keep the input shape."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn.layers import _check


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel gate (Hu et al. 2018)."""

    def __init__(self, channels: int, reduction: int = 16, min_hidden: int = 8) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("reduction", reduction)
        self.channels = channels
        hidden = max(channels // reduction, min(min_hidden, channels))
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels), nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, (3, 4, 5), self.channels)
        s = x.mean(dim=tuple(range(2, x.dim())))
        return x * self.fc(s).view(*s.shape, *([1] * (x.dim() - 2)))


class ECA(nn.Module):
    """Efficient channel attention: 1-D conv over pooled channels (Wang et al. 2020)."""

    def __init__(self, channels: int, kernel_size: int | None = None, gamma: int = 2, b: int = 1):
        super().__init__()
        _check.positive_int("channels", channels)
        if kernel_size is None:
            t = int(abs((math.log2(channels) + b) / gamma))
            kernel_size = t if t % 2 else t + 1
        _check.odd("kernel_size", kernel_size)
        self.channels, self.kernel_size = channels, kernel_size
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, (3, 4, 5), self.channels)
        s = x.mean(dim=tuple(range(2, x.dim())))
        a = torch.sigmoid(self.conv(s.unsqueeze(1))).squeeze(1)
        return x * a.view(*s.shape, *([1] * (x.dim() - 2)))


class GlobalContextBlock(nn.Module):
    """Attention-pooled global context added to every position (GCNet, Cao et al. 2019)."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("reduction", reduction)
        self.channels = channels
        hidden = max(channels // reduction, 1)
        self.key = nn.Conv2d(channels, 1, 1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.LayerNorm([hidden, 1, 1]),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        n, c = x.shape[:2]
        attn = torch.softmax(self.key(x).view(n, 1, -1), dim=-1)
        ctx = torch.bmm(x.reshape(n, c, -1), attn.transpose(1, 2)).view(n, c, 1, 1)
        return x + self.transform(ctx)


class SimAM(nn.Module):
    """Parameter-free 3-D attention from an energy function (Yang et al. 2021)."""

    def __init__(self, e_lambda: float = 1e-4) -> None:
        super().__init__()
        _check.positive("e_lambda", e_lambda)
        self.e_lambda = e_lambda

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4)
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        v = d.sum(dim=(2, 3), keepdim=True) / max(n, 1)
        e_inv = d / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv)


class CoordAttention(nn.Module):
    """Direction-aware attention from H- and W-pooled descriptors (Hou et al. 2021)."""

    def __init__(self, channels: int, reduction: int = 32, min_hidden: int = 8) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("reduction", reduction)
        self.channels = channels
        hidden = max(min_hidden, channels // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.Hardswish()
        )
        self.to_h = nn.Conv2d(hidden, channels, 1)
        self.to_w = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        h, w = x.shape[2:]
        xh = x.mean(dim=3, keepdim=True)
        xw = x.mean(dim=2, keepdim=True).transpose(2, 3)
        y = self.shared(torch.cat([xh, xw], dim=2))
        yh, yw = y.split([h, w], dim=2)
        return x * torch.sigmoid(self.to_h(yh)) * torch.sigmoid(self.to_w(yw.transpose(2, 3)))


class _ZPoolGate(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False), nn.BatchNorm2d(1)
        )

    def forward(self, x: Tensor) -> Tensor:
        z = torch.cat([x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(z))


class TripletAttention(nn.Module):
    """Cross-dimension attention over (C,W), (H,C) and (H,W) via rotations (Misra et al. 2021)."""

    def __init__(self, kernel_size: int = 7, spatial: bool = True) -> None:
        super().__init__()
        _check.odd("kernel_size", kernel_size)
        self.cw, self.hc = _ZPoolGate(kernel_size), _ZPoolGate(kernel_size)
        self.hw = _ZPoolGate(kernel_size) if spatial else None

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4)
        a = self.cw(x.transpose(1, 2)).transpose(1, 2)
        b = self.hc(x.transpose(1, 3)).transpose(1, 3)
        if self.hw is None:
            return (a + b) / 2
        return (a + b + self.hw(x)) / 3


class PolarizedSelfAttention(nn.Module):
    """Channel-only and spatial-only polarized attention (Liu et al. 2021)."""

    def __init__(self, channels: int, mode: str = "parallel") -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.choice("mode", mode, ["parallel", "sequential"])
        if channels < 2:
            raise ValueError("PolarizedSelfAttention needs channels >= 2")
        self.channels, self.mode = channels, mode
        half = channels // 2
        self.ch_v, self.ch_q = nn.Conv2d(channels, half, 1), nn.Conv2d(channels, 1, 1)
        self.ch_up = nn.Sequential(
            nn.Conv2d(half, channels, 1), nn.LayerNorm([channels, 1, 1]), nn.Sigmoid()
        )
        self.sp_v, self.sp_q = nn.Conv2d(channels, half, 1), nn.Conv2d(channels, half, 1)

    def channel_gate(self, x: Tensor) -> Tensor:
        """(N, C, 1, 1) channel weights."""
        n = x.shape[0]
        v = self.ch_v(x).flatten(2)
        q = torch.softmax(self.ch_q(x).flatten(2), dim=-1)
        z = torch.bmm(v, q.transpose(1, 2)).view(n, -1, 1, 1)
        return self.ch_up(z)

    def spatial_gate(self, x: Tensor) -> Tensor:
        """(N, 1, H, W) spatial weights."""
        n, _, h, w = x.shape
        v = self.sp_v(x).flatten(2)
        q = torch.softmax(self.sp_q(x).mean(dim=(2, 3)), dim=-1).unsqueeze(1)
        return torch.sigmoid(torch.bmm(q, v).view(n, 1, h, w))

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        if self.mode == "parallel":
            return x * self.channel_gate(x) + x * self.spatial_gate(x)
        y = x * self.channel_gate(x)
        return y * self.spatial_gate(y)
