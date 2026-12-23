"""Graph layers on (num_nodes, F) features and a (2, E) edge_index [source, target]."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def _check_graph(layer: object, x: Tensor, edge_index: Tensor, features: int) -> None:
    _check.expect_input(layer, x, 2, features, dim=-1)
    name = type(layer).__name__
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"{name} expects edge_index of shape (2, E), got {tuple(edge_index.shape)}"
        )
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} expects an integer edge_index, got {edge_index.dtype}")
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= x.shape[0]):
        raise ValueError(f"{name}: edge_index refers to nodes outside [0, {x.shape[0]})")


def add_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    """edge_index with existing self loops removed and one loop per node appended."""
    keep = edge_index[0] != edge_index[1]
    loops = torch.arange(num_nodes, device=edge_index.device).expand(2, -1)
    return torch.cat([edge_index[:, keep], loops.to(edge_index.dtype)], dim=1)


def scatter_softmax(scores: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax of scores (E, ...) over edges sharing the same target index (E,)."""
    shape = (num_nodes, *scores.shape[1:])
    idx = index.view(-1, *([1] * (scores.dim() - 1))).expand_as(scores)
    smax = scores.new_full(shape, float("-inf")).scatter_reduce(
        0, idx, scores, reduce="amax", include_self=True
    )
    e = (scores - smax.gather(0, idx)).exp()
    denom = scores.new_zeros(shape).index_add_(0, index, e)
    return e / denom.gather(0, idx).clamp_min(1e-16)


class GCNConv(nn.Module):
    """Graph convolution with symmetric normalization D^-½(A+I)D^-½XW (Kipf & Welling 2017)."""

    def __init__(
        self, in_features: int, out_features: int, self_loops: bool = True, bias: bool = True
    ) -> None:
        super().__init__()
        _check.positive_int("in_features", in_features)
        _check.positive_int("out_features", out_features)
        self.in_features, self.out_features, self.self_loops = in_features, out_features, self_loops
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        _check_graph(self, x, edge_index, self.in_features)
        n = x.shape[0]
        ei = edge_index.long()
        if edge_weight is None:
            edge_weight = x.new_ones(ei.shape[1])
        if self.self_loops:
            keep = ei[0] != ei[1]
            ei = add_self_loops(ei, n)
            edge_weight = torch.cat([edge_weight[keep], x.new_ones(n)])
        src, dst = ei
        deg = x.new_zeros(n).index_add_(0, dst, edge_weight.to(x.dtype))
        inv = deg.pow(-0.5).masked_fill(deg == 0, 0)
        norm = inv[src] * edge_weight * inv[dst]
        h = self.linear(x)
        out = h.new_zeros(n, self.out_features).index_add_(
            0, dst, (h[src] * norm[:, None]).to(h.dtype)
        )
        return out + self.bias if self.bias is not None else out


class GATConv(nn.Module):
    """Graph attention: softmax over in-edges of LeakyReLU(aᵀ[Wh_i‖Wh_j]) (Veličković 2018)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        self_loops: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("in_features", in_features)
        _check.positive_int("out_features", out_features)
        _check.positive_int("heads", heads)
        self.in_features, self.out_features, self.heads = in_features, out_features, heads
        self.concat, self.negative_slope, self.self_loops = concat, negative_slope, self_loops
        self.dropout = dropout
        self.linear = nn.Linear(in_features, heads * out_features, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, out_features))
        self.att_dst = nn.Parameter(torch.empty(heads, out_features))
        bound = math.sqrt(6 / (heads + out_features))
        nn.init.uniform_(self.att_src, -bound, bound)
        nn.init.uniform_(self.att_dst, -bound, bound)
        width = heads * out_features if concat else out_features
        self.bias = nn.Parameter(torch.zeros(width)) if bias else None

    def forward(
        self, x: Tensor, edge_index: Tensor, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        _check_graph(self, x, edge_index, self.in_features)
        n, hd, fo = x.shape[0], self.heads, self.out_features
        ei = edge_index.long()
        if self.self_loops:
            ei = add_self_loops(ei, n)
        src, dst = ei
        h = self.linear(x).view(n, hd, fo)
        a_s, a_d = (h * self.att_src).sum(-1), (h * self.att_dst).sum(-1)
        e = F.leaky_relu(a_s[src] + a_d[dst], self.negative_slope)
        alpha = scatter_softmax(e, dst, n)
        alpha_d = F.dropout(alpha, self.dropout, self.training)
        out = h.new_zeros(n, hd, fo).index_add_(0, dst, (h[src] * alpha_d[..., None]).to(h.dtype))
        out = out.reshape(n, hd * fo) if self.concat else out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        return (out, alpha) if return_attention else out


def knn(x: Tensor, k: int) -> Tensor:
    """Indices (B, N, k) of each point's k nearest neighbors in feature space, x (B, C, N)."""
    d = torch.cdist(x.transpose(1, 2), x.transpose(1, 2))
    return d.topk(k, dim=-1, largest=False).indices


class EdgeConv(nn.Module):
    """Dynamic graph conv: kNN on current features, max of MLP([x_i, x_j−x_i]) (DGCNN)."""

    def __init__(self, in_channels: int, out_channels: int, k: int = 20) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.positive_int("k", k)
        self.in_channels, self.k = in_channels, k
        self.mlp = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.in_channels)
        b, c, n = x.shape
        k = min(self.k, n)
        idx = knn(x.detach(), k)
        flat = x.transpose(1, 2).reshape(b * n, c)
        offset = (torch.arange(b, device=x.device) * n).view(b, 1, 1)
        nbr = flat[(idx + offset).reshape(-1)].view(b, n, k, c)
        center = x.transpose(1, 2).unsqueeze(2).expand(-1, -1, k, -1)
        feat = torch.cat([center, nbr - center], dim=-1).permute(0, 3, 1, 2)
        return self.mlp(feat).amax(dim=-1)
