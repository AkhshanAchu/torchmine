"""weight_stats and update_ratio."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torchmine.inspection._common import Section

BARELY = 1e-3
UR_LOW, UR_HIGH = 1e-4, 1e-2


@torch.no_grad()
def weight_stats(model: nn.Module, init_state: dict | None = None, verbose: bool = True) -> Section:
    """Per-parameter mean/std/norm/near-zero fraction and relative change from `init_state`."""
    from torchmine import _console

    rows, barely, frozen = [], [], []
    for name, p in model.named_parameters():
        w = p.detach().float().cpu()
        row: dict[str, Any] = {
            "name": name,
            "shape": "x".join(map(str, w.shape)) or "scalar",
            "mean": float(w.mean()),
            "std": float(w.std()) if w.numel() > 1 else 0.0,
            "norm": float(w.norm()),
            "frac_zero": float((w.abs() < 1e-6).float().mean()),
            "frozen": not p.requires_grad,
            "rel_change": None,
        }
        if init_state is not None and name in init_state:
            w0 = init_state[name].float().cpu()
            if w0.shape == w.shape:
                denom = float(w0.norm())
                diff = float((w - w0).norm())
                row["rel_change"] = diff / denom if denom > 0 else (0.0 if diff == 0 else math.inf)
                if row["rel_change"] < BARELY and p.requires_grad:
                    barely.append(name)
        if not p.requires_grad:
            frozen.append(name)
        rows.append(row)
    notes = []
    if barely:
        notes.append(
            f"{len(barely)} trainable tensors barely moved (<{BARELY:g} relative "
            f"change): {', '.join(barely[:5])} → check their lr / grads / whether "
            "they're used"
        )
    if frozen:
        notes.append(f"{len(frozen)} frozen tensors (requires_grad=False)")
    sec = Section(
        "Weights",
        {"barely_learned": barely, "frozen": frozen, "has_init": init_state is not None},
        notes,
        rows,
    )
    _console.echo(str(sec), verbose=verbose)
    return sec


def _load_ratios(source: Any) -> dict[str, list[float]]:
    if isinstance(source, dict):
        return source
    if hasattr(source, "update_ratios"):
        return dict(source.update_ratios)
    path = Path(source)
    if path.is_dir():
        path = path / "update_ratios.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def update_ratio(source: Any | str | os.PathLike, verbose: bool = True) -> Section:
    """Median ‖Δw‖/‖w‖ per layer from a Trainer, its run folder, or a {name: [ratios]} dict.

    Healthy band is roughly 1e-4..1e-2 (~1e-3 typical)."""
    from torchmine import _console

    ratios = _load_ratios(source)
    rows, low, high = [], [], []
    for name, vals in ratios.items():
        if not vals:
            continue
        s = sorted(vals)
        med = s[len(s) // 2]
        rows.append({"name": name, "median": med, "last": vals[-1], "n": len(vals)})
        if med < UR_LOW:
            low.append(name)
        elif med > UR_HIGH:
            high.append(name)
    notes = []
    if low:
        notes.append(
            f"{len(low)} layers update slowly (<{UR_LOW:g}): {', '.join(low[:5])} → "
            "raise their lr or check for vanishing gradients"
        )
    if high:
        notes.append(
            f"{len(high)} layers update fast (>{UR_HIGH:g}): {', '.join(high[:5])} → "
            "lower lr or add warmup/clipping"
        )
    if rows and not (low or high):
        notes.append("all layers within the 1e-4..1e-2 band")
    sec = Section("Update ratios", {"slow": low, "fast": high}, notes, rows)
    _console.echo(str(sec), verbose=verbose)
    return sec
