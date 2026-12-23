"""Input-conditioned convolutions: kernels mixed or generated per sample / per pixel."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def _per_sample_conv(
    x: Tensor, w: Tensor, b: Tensor | None, stride: int, padding: int, dilation: int, groups: int
) -> Tensor:
    n = x.shape[0]
    out = F.conv2d(
        x.reshape(1, -1, *x.shape[2:]),
        w.reshape(-1, *w.shape[2:]),
        None if b is None else b.reshape(-1),
        stride,
        padding,
        dilation,
        groups * n,
    )
    return out.reshape(n, -1, *out.shape[2:])


class _ExpertConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_experts: int,
        stride: int,
        dilation: int,
        groups: int,
        bias: bool,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.positive_int("num_experts", num_experts)
        _check.positive_int("stride", stride)
        _check.positive_int("dilation", dilation)
        _check.positive_int("groups", groups)
        _check.divisible("in_channels", in_channels, "groups", groups)
        _check.divisible("out_channels", out_channels, "groups", groups)
        self.in_channels, self.out_channels, self.kernel_size = (
            in_channels,
            out_channels,
            kernel_size,
        )
        self.num_experts, self.stride, self.dilation, self.groups = (
            num_experts,
            stride,
            dilation,
            groups,
        )
        self.padding = dilation * (kernel_size // 2)
        shape = (num_experts, out_channels, in_channels // groups, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.empty(shape))
        for e in range(num_experts):
            nn.init.kaiming_uniform_(self.weight[e], a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(num_experts, out_channels)) if bias else None

    def _mix(self, x: Tensor, r: Tensor) -> Tensor:
        w = torch.einsum("ne,eoikl->noikl", r, self.weight)
        b = r @ self.bias if self.bias is not None else None
        return _per_sample_conv(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class CondConv2d(_ExpertConv2d):
    """Per-sample kernel = Σ sigmoid-routed experts (Yang et al. 2019)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        num_experts: int = 4,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, num_experts, stride, dilation, groups, bias
        )
        self.dropout = nn.Dropout(dropout)
        self.router = nn.Linear(in_channels, num_experts)

    def routing(self, x: Tensor) -> Tensor:
        """Expert weights (N, num_experts) in (0, 1)."""
        return torch.sigmoid(self.router(self.dropout(x.mean(dim=(2, 3)))))

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        return self._mix(x, self.routing(x))


class DynamicConv2d(_ExpertConv2d):
    """Per-sample kernel = Σ softmax(attention/T) experts (Chen et al. 2020)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        num_experts: int = 4,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        reduction: int = 4,
        temperature: float = 30.0,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, num_experts, stride, dilation, groups, bias
        )
        _check.positive_int("reduction", reduction)
        _check.positive("temperature", temperature)
        self.temperature = temperature
        hidden = max(in_channels // reduction, 4)
        self.attention = nn.Sequential(
            nn.Linear(in_channels, hidden), nn.ReLU(), nn.Linear(hidden, num_experts)
        )

    def routing(self, x: Tensor) -> Tensor:
        """Expert weights (N, num_experts), rows sum to 1."""
        return torch.softmax(self.attention(x.mean(dim=(2, 3))) / self.temperature, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        return self._mix(x, self.routing(x))


class ODConv2d(_ExpertConv2d):
    """Omni-dimensional dynamic conv: spatial, in/out-channel, expert attention (Li 2022)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        num_experts: int = 4,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        reduction: float = 0.0625,
        min_hidden: int = 16,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, num_experts, stride, dilation, groups, False
        )
        _check.positive("reduction", reduction)
        _check.positive("temperature", temperature)
        self.temperature = temperature
        hidden = max(int(in_channels * reduction), min_hidden)
        self.squeeze = nn.Sequential(nn.Linear(in_channels, hidden), nn.ReLU())
        self.to_in = nn.Linear(hidden, in_channels // groups)
        self.to_out = nn.Linear(hidden, out_channels)
        self.to_spatial = nn.Linear(hidden, kernel_size * kernel_size)
        self.to_expert = nn.Linear(hidden, num_experts)

    def attentions(self, x: Tensor) -> dict[str, Tensor]:
        """The four attention tensors for input x."""
        h = self.squeeze(x.mean(dim=(2, 3)))
        t = self.temperature
        k = self.kernel_size
        return {
            "in": torch.sigmoid(self.to_in(h) / t),
            "out": torch.sigmoid(self.to_out(h) / t),
            "spatial": torch.sigmoid(self.to_spatial(h) / t).view(-1, k, k),
            "expert": torch.softmax(self.to_expert(h) / t, dim=1),
        }

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        a = self.attentions(x)
        w = torch.einsum("ne,eoikl->noikl", a["expert"], self.weight)
        w = w * a["spatial"][:, None, None] * a["in"][:, None, :, None, None]
        w = w * a["out"][:, :, None, None, None]
        return _per_sample_conv(x, w, None, self.stride, self.padding, self.dilation, self.groups)


class Involution2d(nn.Module):
    """Per-pixel kernels generated from the pixel, shared across channels (Li et al. 2021)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        group_channels: int = 16,
        reduction: int = 4,
    ) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.odd("kernel_size", kernel_size)
        _check.positive_int("stride", stride)
        _check.positive_int("group_channels", group_channels)
        _check.positive_int("reduction", reduction)
        group_channels = min(group_channels, channels)
        _check.divisible("channels", channels, "group_channels", group_channels)
        self.channels, self.kernel_size, self.stride = channels, kernel_size, stride
        self.groups = channels // group_channels
        hidden = max(channels // reduction, 1)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU()
        )
        self.span = nn.Conv2d(hidden, kernel_size * kernel_size * self.groups, 1)
        self.pool = nn.AvgPool2d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        n, c, h, w = x.shape
        k, g = self.kernel_size, self.groups
        kernel = self.span(self.reduce(self.pool(x)))
        ho, wo = kernel.shape[-2:]
        kernel = kernel.view(n, g, 1, k * k, ho, wo)
        patches = F.unfold(x, k, padding=k // 2, stride=self.stride)
        patches = patches.view(n, g, c // g, k * k, ho, wo)
        return (kernel * patches).sum(dim=3).view(n, c, ho, wo)
