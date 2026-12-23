"""MLP token mixers for (N, L, D) sequences with a fixed number of tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn.layers import _check


def _mlp(dim: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
    )


class MixerBlock(nn.Module):
    """Token-mixing MLP across L, then channel-mixing MLP across D (MLP-Mixer, Tolstikhin 2021)."""

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        token_hidden: int | None = None,
        channel_hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check.positive_int("num_tokens", num_tokens)
        _check.positive_int("dim", dim)
        self.num_tokens, self.dim = num_tokens, dim
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.token_mlp = _mlp(num_tokens, token_hidden or max(num_tokens // 2, 1), dropout)
        self.channel_mlp = _mlp(dim, channel_hidden or 4 * dim, dropout)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        if x.shape[1] != self.num_tokens:
            raise ValueError(f"MixerBlock was built for {self.num_tokens} tokens, got {x.shape[1]}")
        x = x + self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mlp(self.norm2(x))


class SpatialGatingUnit(nn.Module):
    """Split channels, gate one half by a near-identity linear map across tokens (gMLP)."""

    def __init__(self, dim: int, num_tokens: int, causal: bool = False) -> None:
        super().__init__()
        _check.positive_int("dim", dim)
        _check.positive_int("num_tokens", num_tokens)
        if dim % 2:
            raise ValueError(f"SpatialGatingUnit needs an even dim to split, got {dim}")
        self.dim, self.num_tokens, self.causal = dim, num_tokens, causal
        self.norm = nn.LayerNorm(dim // 2)
        self.weight = nn.Parameter(torch.empty(num_tokens, num_tokens).uniform_(-1e-3, 1e-3))
        self.bias = nn.Parameter(torch.ones(num_tokens))

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        if x.shape[1] != self.num_tokens:
            raise ValueError(
                f"SpatialGatingUnit was built for {self.num_tokens} tokens, got {x.shape[1]}"
            )
        u, v = x.chunk(2, dim=-1)
        w = self.weight.tril() if self.causal else self.weight
        v = torch.einsum("st,ntd->nsd", w, self.norm(v)) + self.bias[:, None]
        return u * v


class GMLPBlock(nn.Module):
    """Pre-norm gMLP block: proj up, GELU, spatial gating, proj down, residual (Liu et al. 2021)."""

    def __init__(
        self, dim: int, num_tokens: int, hidden: int | None = None, causal: bool = False
    ) -> None:
        super().__init__()
        _check.positive_int("dim", dim)
        hidden = hidden or 6 * dim
        if hidden % 2:
            raise ValueError(f"hidden must be even, got {hidden}")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, hidden)
        self.sgu = SpatialGatingUnit(hidden, num_tokens, causal)
        self.down = nn.Linear(hidden // 2, dim)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        return x + self.down(self.sgu(nn.functional.gelu(self.up(self.norm(x)))))
