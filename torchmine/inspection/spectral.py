"""spectral: singular-value diagnostics per weight matrix (heuristics)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.inspection._common import Section

_CONV = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)


def _svals(W: torch.Tensor, max_dim: int) -> torch.Tensor:
    if min(W.shape) > max_dim:
        q = min(512, min(W.shape))
        _, s, _ = torch.svd_lowrank(W, q=q, niter=4)
        return s
    return torch.linalg.svdvals(W)


def powerlaw_alpha(eigs: torch.Tensor) -> float | None:
    """MLE power-law exponent of the eigenvalue tail above the median (Hill-type estimator)."""
    eigs = eigs[eigs > 1e-12].double()
    if eigs.numel() < 4:
        return None
    xmin = eigs.median()
    tail = eigs[eigs >= xmin]
    logs = torch.log(tail / xmin).sum()
    if logs <= 0:
        return None
    return float(1 + tail.numel() / logs)


@torch.no_grad()
def spectral(model: nn.Module, max_dim: int = 4096, verbose: bool = True) -> Section:
    """Stable rank, effective rank and heavy-tail alpha for Linear/Conv weights.

    alpha ~2–6 usually well-trained, > 6 under-trained, < 2 possibly over-fit (heuristic)."""
    rows = []
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Linear, *_CONV)) or getattr(m, "weight", None) is None:
            continue
        W = m.weight.detach().float().cpu()
        W = W.reshape(W.shape[0], -1)
        if min(W.shape) < 2:
            continue
        s = _svals(W, max_dim)
        fro2 = float((W * W).sum())
        smax = float(s[0])
        p = s / s.sum()
        ent = float(-(p * torch.log(p.clamp(min=1e-30))).sum())
        alpha = powerlaw_alpha(s * s)
        hint = None
        if alpha is not None:
            hint = "under-trained?" if alpha > 6 else ("over-fit?" if alpha < 2 else "ok")
        rows.append(
            {
                "name": name,
                "shape": "x".join(map(str, W.shape)),
                "spectral_norm": smax,
                "stable_rank": fro2 / (smax * smax) if smax else 0.0,
                "effective_rank": math.exp(ent),
                "alpha": alpha,
                "hint": hint,
            }
        )
    alphas = [r["alpha"] for r in rows if r["alpha"] is not None]
    notes = [
        "alpha bands are heuristics (WeightWatcher-style); compare layers, don't over-read "
        "single values"
    ]
    under = [r["name"] for r in rows if r["hint"] == "under-trained?"]
    over = [r["name"] for r in rows if r["hint"] == "over-fit?"]
    if under:
        notes.append(f"alpha > 6 in {', '.join(under[:5])} → may be under-trained")
    if over:
        notes.append(
            f"alpha < 2 in {', '.join(over[:5])} → may be over-fit / over-regularized "
            "toward a few directions"
        )
    data = {"mean_alpha": sum(alphas) / len(alphas) if alphas else None}
    sec = Section("Spectral", data, notes, rows)
    _console.echo(str(sec), verbose=verbose)
    return sec
