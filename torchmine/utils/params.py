"""Parameter counting and freezing."""

from __future__ import annotations

import torch.nn as nn


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of (optionally only trainable) parameters, counting shared tensors once."""
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) in seen or (trainable_only and not p.requires_grad):
            continue
        seen.add(id(p))
        total += p.numel()
    return total


def freeze(module: nn.Module) -> nn.Module:
    """Set `requires_grad=False` on all parameters. Returns the module."""
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def unfreeze(module: nn.Module) -> nn.Module:
    """Set `requires_grad=True` on all parameters. Returns the module."""
    for p in module.parameters():
        p.requires_grad_(True)
    return module


def trainable_summary(model: nn.Module) -> list[dict]:
    """Per top-level child: trainable and frozen parameter counts."""
    rows = []
    for name, child in model.named_children():
        t = count_params(child, trainable_only=True)
        a = count_params(child)
        rows.append({"module": name, "trainable": t, "frozen": a - t})
    return rows
