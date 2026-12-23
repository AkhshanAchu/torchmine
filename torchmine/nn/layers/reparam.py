"""Structurally reparameterizable blocks: train multi-branch, deploy as one conv."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def _fuse_bn(weight: Tensor, bn: nn.BatchNorm2d) -> tuple[Tensor, Tensor]:
    std = (bn.running_var + bn.eps).sqrt()
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    return weight * t, bn.bias - bn.running_mean * bn.weight / std


class RepVGGBlock(nn.Module):
    """3×3+BN, 1×1+BN and identity-BN branches summed, then ReLU (Ding et al. 2021).

    Call `reparameterize()` after training to collapse into a single 3×3 conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.positive_int("groups", groups)
        _check.divisible("in_channels", in_channels, "groups", groups)
        _check.divisible("out_channels", out_channels, "groups", groups)
        self.in_channels, self.out_channels, self.stride, self.groups = (
            in_channels,
            out_channels,
            stride,
            groups,
        )
        self.act = nn.ReLU() if act else nn.Identity()
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, 0, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        same = in_channels == out_channels and stride == 1
        self.identity = nn.BatchNorm2d(in_channels) if same else None
        self.fused: nn.Conv2d | None = None

    @property
    def deployed(self) -> bool:
        """True once reparameterize() has replaced the branches."""
        return self.fused is not None

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        if self.fused is not None:
            return self.act(self.fused(x))
        y = self.conv3(x) + self.conv1(x)
        if self.identity is not None:
            y = y + self.identity(x)
        return self.act(y)

    def fused_kernel(self) -> tuple[Tensor, Tensor]:
        """(weight, bias) of the single 3×3 conv equal to this block in eval mode."""
        cin = self.in_channels // self.groups
        w3, b3 = _fuse_bn(self.conv3[0].weight, self.conv3[1])
        w1, b1 = _fuse_bn(self.conv1[0].weight, self.conv1[1])
        w, b = w3 + F.pad(w1, [1, 1, 1, 1]), b3 + b1
        if self.identity is not None:
            eye = torch.zeros(self.in_channels, cin, 3, 3, device=w.device, dtype=w.dtype)
            for i in range(self.in_channels):
                eye[i, i % cin, 1, 1] = 1.0
            wi, bi = _fuse_bn(eye, self.identity)
            w, b = w + wi, b + bi
        return w, b

    @torch.no_grad()
    def reparameterize(self) -> RepVGGBlock:
        """Collapse branches into one conv in place; returns self. Output matches eval mode."""
        if self.fused is not None:
            return self
        w, b = self.fused_kernel()
        conv = nn.Conv2d(
            self.in_channels, self.out_channels, 3, self.stride, 1, groups=self.groups, bias=True
        ).to(w)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.fused = conv
        del self.conv3, self.conv1, self.identity
        self.identity = None
        return self
