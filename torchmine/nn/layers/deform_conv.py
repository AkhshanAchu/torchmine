"""Deformable convolution (DCNv1/v2) in pure PyTorch via bilinear sampling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def deform_conv2d(
    x: Tensor,
    offset: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    mask: Tensor | None = None,
) -> Tensor:
    """Deformable conv with torchvision.ops.deform_conv2d's offset/mask layout; CPU-safe.

    Args:
        offset: (N, 2·G·kh·kw, Ho, Wo) as (dy, dx) pairs per kernel tap, G offset groups.
        mask: optional (N, G·kh·kw, Ho, Wo) modulation (DCNv2).
    """
    n, c, h, w = x.shape
    out_c, cin_g, kh, kw = weight.shape
    groups = c // cin_g
    kk = kh * kw
    ho, wo = offset.shape[-2:]
    og = offset.shape[1] // (2 * kk)
    if offset.shape[1] != 2 * og * kk or og == 0 or c % og:
        raise ValueError(f"offset has {offset.shape[1]} channels; need 2·G·{kk} with C % G == 0")
    off = offset.view(n, og, kk, 2, ho, wo)
    dev, dt = x.device, x.dtype
    ky, kx = torch.meshgrid(
        torch.arange(kh, device=dev, dtype=dt) * dilation,
        torch.arange(kw, device=dev, dtype=dt) * dilation,
        indexing="ij",
    )
    oy = torch.arange(ho, device=dev, dtype=dt) * stride - padding
    ox = torch.arange(wo, device=dev, dtype=dt) * stride - padding
    py = oy.view(1, 1, 1, ho, 1) + ky.reshape(1, 1, kk, 1, 1) + off[:, :, :, 0]
    px = ox.view(1, 1, 1, 1, wo) + kx.reshape(1, 1, kk, 1, 1) + off[:, :, :, 1]
    grid = torch.stack([(2 * px + 1) / w - 1, (2 * py + 1) / h - 1], dim=-1)
    grid = grid.view(n * og, kk * ho, wo, 2)
    xs = x.reshape(n * og, c // og, h, w)
    sampled = F.grid_sample(xs, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    sampled = sampled.view(n, og, c // og, kk, ho, wo)
    if mask is not None:
        sampled = sampled * mask.view(n, og, 1, kk, ho, wo)
    cols = sampled.reshape(n, groups, cin_g * kk, ho * wo)
    wmat = weight.view(groups, out_c // groups, cin_g * kk)
    out = torch.einsum("gok,ngkl->ngol", wmat, cols).reshape(n, out_c, ho, wo)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out


class DeformConv2d(nn.Module):
    """Conv sampling at learned per-pixel offsets (DCNv1 Dai 2017; modulated DCNv2 Zhu 2019)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        offset_groups: int = 1,
        modulated: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.positive_int("stride", stride)
        _check.positive_int("dilation", dilation)
        _check.positive_int("groups", groups)
        _check.positive_int("offset_groups", offset_groups)
        _check.divisible("in_channels", in_channels, "groups", groups)
        _check.divisible("out_channels", out_channels, "groups", groups)
        _check.divisible("in_channels", in_channels, "offset_groups", offset_groups)
        self.in_channels, self.out_channels, self.kernel_size = (
            in_channels,
            out_channels,
            kernel_size,
        )
        self.stride, self.dilation, self.modulated = stride, dilation, modulated
        self.padding = dilation * (kernel_size // 2)
        kk = kernel_size * kernel_size
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        n_off = offset_groups * kk * (3 if modulated else 2)
        self.offset_conv = nn.Conv2d(
            in_channels, n_off, kernel_size, stride, self.padding, dilation
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self._n_offset = offset_groups * kk * 2

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        o = self.offset_conv(x)
        offset, mask = o[:, : self._n_offset], None
        if self.modulated:
            mask = torch.sigmoid(o[:, self._n_offset :])
        return deform_conv2d(
            x, offset, self.weight, self.bias, self.stride, self.padding, self.dilation, mask
        )
