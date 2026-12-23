"""Uniform B-spline grids and basis evaluation (Cox–de Boor)."""

from __future__ import annotations

import torch
from torch import Tensor


def uniform_grid(
    grid_size: int, order: int, lo: float, hi: float, rows: int = 1, dtype=None
) -> Tensor:
    h = (hi - lo) / grid_size
    knots = torch.arange(-order, grid_size + order + 1, dtype=dtype or torch.float32) * h + lo
    return knots.expand(rows, -1).contiguous()


def bspline_basis(x: Tensor, grid: Tensor, order: int) -> Tensor:
    """B-spline bases of `order` at x (..., R) on knots (R, G+2k+1); returns (..., R, G+k)."""
    x = x.unsqueeze(-1)
    b = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
    for k in range(1, order + 1):
        left = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)])
        right = (grid[:, k + 1 :] - x) / (grid[:, k + 1 :] - grid[:, 1:-k])
        b = left * b[..., :-1] + right * b[..., 1:]
    return b
