"""Difference convolutions (central, angular, radial) computed as one reparameterized conv."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check

_AD_PERM = [3, 0, 1, 6, 4, 2, 7, 8, 5]
_RD_OUTER = [0, 2, 4, 10, 14, 20, 22, 24]
_RD_INNER = [6, 7, 8, 11, 13, 16, 17, 18]


class _KernelConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        groups: int,
        bias: bool,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.positive_int("stride", stride)
        _check.positive_int("dilation", dilation)
        _check.positive_int("groups", groups)
        _check.divisible("in_channels", in_channels, "groups", groups)
        _check.divisible("out_channels", out_channels, "groups", groups)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.dilation, self.groups = (
            kernel_size,
            stride,
            dilation,
            groups,
        )
        ref = nn.Conv2d(in_channels, out_channels, kernel_size, groups=groups, bias=bias)
        self.weight = ref.weight
        self.bias = ref.bias

    def effective_weight(self) -> Tensor:
        """The plain conv kernel equivalent to this layer."""
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        w = self.effective_weight()
        pad = self.dilation * (w.shape[-1] // 2)
        return F.conv2d(x, w, self.bias, self.stride, pad, self.dilation, self.groups)

    def to_conv2d(self) -> nn.Conv2d:
        """A new nn.Conv2d computing the same function (for deployment)."""
        w = self.effective_weight().detach()
        conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            w.shape[-1],
            self.stride,
            self.dilation * (w.shape[-1] // 2),
            self.dilation,
            self.groups,
            bias=self.bias is not None,
        ).to(w)
        conv.weight.data.copy_(w)
        if self.bias is not None:
            conv.bias.data.copy_(self.bias.detach())
        return conv


class CDConv2d(_KernelConv2d):
    """Central difference conv: conv(x) − θ·Σw·x_center (Yu et al. 2020). θ=0 is a plain conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        theta: float = 0.7,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, dilation, groups, bias)
        _check.in_range("theta", theta, 0.0, 1.0, hi_open=False)
        self.theta = theta

    def effective_weight(self) -> Tensor:
        w = self.weight
        if self.theta == 0:
            return w
        c = self.kernel_size // 2
        center = torch.zeros_like(w)
        center[:, :, c, c] = w.sum(dim=(2, 3))
        return w - self.theta * center


class PixelDifferenceConv2d(_KernelConv2d):
    """PiDiNet pixel difference conv; mode "cv" vanilla, "cd" central, "ad" angular, "rd" radial."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mode: str = "cd",
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        _check.choice("mode", mode, ["cv", "cd", "ad", "rd"])
        super().__init__(in_channels, out_channels, 3, stride, dilation, groups, bias)
        self.mode = mode

    def effective_weight(self) -> Tensor:
        w = self.weight
        if self.mode == "cv":
            return w
        if self.mode == "cd":
            center = torch.zeros_like(w)
            center[:, :, 1, 1] = w.sum(dim=(2, 3))
            return w - center
        flat = w.flatten(2)
        if self.mode == "ad":
            return (flat - flat[:, :, _AD_PERM]).view_as(w)
        buf = flat.new_zeros(*flat.shape[:2], 25)
        ring = flat[:, :, [0, 1, 2, 3, 5, 6, 7, 8]]
        buf[:, :, _RD_OUTER] = ring
        buf[:, :, _RD_INNER] = -ring
        return buf.view(*w.shape[:2], 5, 5)

    def extra_repr(self) -> str:
        return f"{self.in_channels}, {self.out_channels}, mode={self.mode!r}"
