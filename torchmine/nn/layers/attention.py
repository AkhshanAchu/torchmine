"""Attention and modulation layers. Vision layers take (N, C, H, W); token layers (N, L, D)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def _heads(name: str, dim: int, heads: int) -> None:
    _check.positive_int(name, dim)
    _check.positive_int("heads", heads)
    _check.divisible(name, dim, "heads", heads)


class CrissCrossAttention(nn.Module):
    """Each pixel attends to its row and column; residual γ starts at 0 (CCNet, Huang 2019)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("reduction", reduction)
        self.channels = channels
        qk = max(channels // reduction, 1)
        self.q, self.k = nn.Conv2d(channels, qk, 1), nn.Conv2d(channels, qk, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        h = x.shape[2]
        q, k, v = self.q(x), self.k(x), self.v(x)
        e_h = torch.einsum("nchw,ncgw->nhwg", q, k)
        self_mask = torch.eye(h, dtype=torch.bool, device=x.device).view(h, 1, h)
        e_h = e_h.masked_fill(self_mask, float("-inf"))
        e_w = torch.einsum("nchw,nchg->nhwg", q, k)
        att = torch.softmax(torch.cat([e_h, e_w], dim=-1), dim=-1)
        a_h, a_w = att[..., :h], att[..., h:]
        out = torch.einsum("nhwg,ncgw->nchw", a_h, v) + torch.einsum("nhwg,nchg->nchw", a_w, v)
        return self.gamma * out + x


class AxialAttention2d(nn.Module):
    """Multi-head self-attention along H, then along W (Ho et al. 2019)."""

    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        _heads("channels", channels, heads)
        self.channels = channels
        self.row = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.col = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        n, c, h, w = x.shape
        t = x.permute(0, 3, 2, 1).reshape(n * w, h, c)
        t = self.col(t, t, t, need_weights=False)[0].view(n, w, h, c).transpose(1, 2)
        t = t.reshape(n * h, w, c)
        t = self.row(t, t, t, need_weights=False)[0].view(n, h, w, c)
        return t.permute(0, 3, 1, 2).contiguous()


def _windows(size: int, k: int, device: torch.device) -> Tensor:
    start = (torch.arange(size, device=device) - k // 2).clamp(0, size - k)
    return start[:, None] + torch.arange(k, device=device)


class NeighborhoodAttention2d(nn.Module):
    """Each pixel attends to its k×k neighbors, windows clamped at borders (NAT, Hassani 2023)."""

    def __init__(
        self, channels: int, heads: int = 4, kernel_size: int = 7, qkv_bias: bool = True
    ) -> None:
        super().__init__()
        _heads("channels", channels, heads)
        _check.odd("kernel_size", kernel_size)
        self.channels, self.heads, self.kernel_size = channels, heads, kernel_size
        self.scale = (channels // heads) ** -0.5
        self.qkv = nn.Linear(channels, 3 * channels, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.rpb = nn.Parameter(torch.zeros(heads, 2 * kernel_size - 1, 2 * kernel_size - 1))
        nn.init.trunc_normal_(self.rpb, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        n, c, h, w = x.shape
        k, nh = self.kernel_size, self.heads
        if h < k or w < k:
            raise ValueError(f"NeighborhoodAttention2d needs H, W >= kernel_size={k}, got {h}x{w}")
        qkv = self.qkv(x.permute(0, 2, 3, 1)).view(n, h, w, 3, nh, c // nh)
        q, kk, v = qkv.permute(3, 0, 4, 1, 2, 5)
        rows, cols = _windows(h, k, x.device), _windows(w, k, x.device)
        ri, ci = rows[:, None, :, None], cols[None, :, None, :]
        keys, vals = kk[:, :, ri, ci], v[:, :, ri, ci]
        attn = torch.einsum("nahwd,nahwijd->nahwij", q * self.scale, keys)
        rel_r = rows - torch.arange(h, device=x.device)[:, None] + k - 1
        rel_c = cols - torch.arange(w, device=x.device)[:, None] + k - 1
        attn = attn + self.rpb[:, rel_r[:, None, :, None], rel_c[None, :, None, :]]
        attn = torch.softmax(attn.flatten(-2), dim=-1).view_as(attn)
        out = torch.einsum("nahwij,nahwijd->nhwad", attn, vals).reshape(n, h, w, c)
        return self.proj(out).permute(0, 3, 1, 2).contiguous()


class ExternalAttention(nn.Module):
    """Attention against two small learnable memories, linear in L (Guo et al. 2021)."""

    def __init__(self, dim: int, memory: int = 64) -> None:
        super().__init__()
        _check.positive_int("dim", dim)
        _check.positive_int("memory", memory)
        self.dim = dim
        self.mk = nn.Linear(dim, memory, bias=False)
        self.mv = nn.Linear(memory, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        attn = torch.softmax(self.mk(x), dim=1)
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
        return self.mv(attn)


class FocalModulation(nn.Module):
    """Gated multi-level depthwise context modulates a query projection (FocalNet, Yang 2022)."""

    def __init__(
        self,
        channels: int,
        focal_level: int = 2,
        focal_window: int = 3,
        focal_factor: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("focal_level", focal_level)
        _check.odd("focal_window", focal_window)
        _check.positive_int("focal_factor", focal_factor)
        if focal_factor % 2:
            raise ValueError(f"focal_factor must be even to keep kernels odd, got {focal_factor}")
        self.channels, self.focal_level = channels, focal_level
        self.f = nn.Conv2d(channels, 2 * channels + focal_level + 1, 1)
        self.h = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        for lvl in range(focal_level):
            ks = focal_factor * lvl + focal_window
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, ks, padding=ks // 2, groups=channels, bias=False),
                    nn.GELU(),
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        c, lv = self.channels, self.focal_level
        q, ctx, gates = self.f(x).split([c, c, lv + 1], dim=1)
        ctx_all = torch.zeros_like(ctx)
        for i, layer in enumerate(self.layers):
            ctx = layer(ctx)
            ctx_all = ctx_all + ctx * gates[:, i : i + 1]
        glob = F.gelu(ctx.mean(dim=(2, 3), keepdim=True))
        ctx_all = ctx_all + glob * gates[:, lv:]
        return self.drop(self.proj(q * self.h(ctx_all)))


class CrossCovarianceAttention(nn.Module):
    """Attention across channels (d×d per head), linear in L (XCiT, El-Nouby et al. 2021)."""

    def __init__(self, dim: int, heads: int = 8, qkv_bias: bool = False) -> None:
        super().__init__()
        _heads("dim", dim, heads)
        self.dim, self.heads = dim, heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        n, length, d = x.shape
        qkv = self.qkv(x).view(n, length, 3, self.heads, d // self.heads).permute(2, 0, 3, 4, 1)
        q, k, v = F.normalize(qkv[0], dim=-1), F.normalize(qkv[1], dim=-1), qkv[2]
        attn = torch.softmax(q @ k.transpose(-2, -1) * self.temperature, dim=-1)
        out = (attn @ v).permute(0, 3, 1, 2).reshape(n, length, d)
        return self.proj(out)


class MultiHeadLatentAttention(nn.Module):
    """Attention with K/V decompressed from a small shared latent (DeepSeek-V2 MLA)."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        kv_latent_dim: int | None = None,
        q_latent_dim: int | None = None,
        causal: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _heads("dim", dim, heads)
        kv_latent_dim = kv_latent_dim or max(dim // 4, 1)
        _check.positive_int("kv_latent_dim", kv_latent_dim)
        self.dim, self.heads, self.causal, self.dropout = dim, heads, causal, dropout
        self.kv_latent_dim = kv_latent_dim
        if q_latent_dim:
            self.q_proj: nn.Module = nn.Sequential(
                nn.Linear(dim, q_latent_dim, bias=False),
                nn.LayerNorm(q_latent_dim),
                nn.Linear(q_latent_dim, dim, bias=False),
            )
        else:
            self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_down = nn.Linear(dim, kv_latent_dim, bias=False)
        self.kv_norm = nn.LayerNorm(kv_latent_dim)
        self.k_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def latent(self, x: Tensor) -> Tensor:
        """Compressed KV latent (N, L, kv_latent_dim); this is what an inference cache stores."""
        return self.kv_norm(self.kv_down(x))

    def forward(
        self, x: Tensor, attn_mask: Tensor | None = None, latent_cache: Tensor | None = None
    ) -> Tensor:
        _check.expect_input(self, x, 3, self.dim, dim=-1)
        n, length, d = x.shape
        c = self.latent(x)
        if latent_cache is not None:
            c = torch.cat([latent_cache, c], dim=1)

        def split(t: Tensor) -> Tensor:
            return t.view(n, -1, self.heads, d // self.heads).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_up(c)), split(self.v_up(c))
        causal = self.causal and attn_mask is None
        if causal and latent_cache is not None:
            s = c.shape[1]
            attn_mask = torch.ones(length, s, dtype=torch.bool, device=x.device).tril(s - length)
            causal = False
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        return self.out(out.transpose(1, 2).reshape(n, length, d))
