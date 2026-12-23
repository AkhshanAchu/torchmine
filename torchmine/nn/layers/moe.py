"""Sparsely-gated mixture of experts for (..., dim) inputs."""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check


def _default_expert(dim: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))


class MixtureOfExperts(nn.Module):
    """Top-k routed experts with a Switch-style load-balancing loss (Shazeer 2017; Fedus 2021).

    After each forward, `aux_loss` holds the balancing loss; add `coef * moe.aux_loss` to your loss.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        hidden: int | None = None,
        expert: Optional[Callable[[int, int], nn.Module]] = None,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__()
        _check.positive_int("dim", dim)
        _check.positive_int("num_experts", num_experts)
        _check.positive_int("top_k", top_k)
        _check.positive("noise_std", noise_std, allow_zero=True)
        if top_k > num_experts:
            raise ValueError(f"top_k={top_k} cannot exceed num_experts={num_experts}")
        self.dim, self.num_experts, self.top_k, self.noise_std = dim, num_experts, top_k, noise_std
        make = expert or _default_expert
        hidden = hidden or 4 * dim
        self.experts = nn.ModuleList(make(dim, hidden) for _ in range(num_experts))
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.aux_loss: Tensor = torch.zeros(())
        self.last_load: Tensor = torch.zeros(num_experts)

    def route(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(probs (T, E), top-k weights (T, k) summing to 1, top-k indices (T, k))."""
        logits = self.gate(tokens)
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std
        probs = torch.softmax(logits.float(), dim=-1)
        w, idx = probs.topk(self.top_k, dim=-1)
        return probs, w / w.sum(-1, keepdim=True), idx

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, range(2, 9), self.dim, dim=-1)
        tokens = x.reshape(-1, self.dim)
        probs, w, idx = self.route(tokens)
        out = torch.zeros_like(tokens)
        for e, expert in enumerate(self.experts):
            hit = idx == e
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            gate = (w * hit).sum(-1)[rows].unsqueeze(-1)
            out.index_add_(0, rows, (expert(tokens[rows]) * gate).to(out.dtype))
        load = F.one_hot(idx, self.num_experts).float().sum(1).mean(0) / self.top_k
        self.last_load = load.detach()
        self.aux_loss = self.num_experts * (load * probs.mean(0)).sum()
        return out.view_as(x)
