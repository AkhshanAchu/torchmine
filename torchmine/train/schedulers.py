"""Warmup schedulers and LR schedule plotting."""

from __future__ import annotations

import copy
import math
import os
import warnings
from collections import defaultdict
from typing import Any, Callable

import torch
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR


def _per_batch(s):
    s._torchmine_per_batch = True
    return s


def warmup_cosine(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0
) -> LambdaLR:
    """Linear warmup then cosine decay to `min_lr_ratio * base_lr`. Step per batch."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return _per_batch(LambdaLR(optimizer, fn))


def warmup_linear(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> LambdaLR:
    """Linear warmup then linear decay to 0. Step per batch."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return _per_batch(LambdaLR(optimizer, fn))


def one_cycle(
    optimizer: torch.optim.Optimizer, max_lr: float | list[float], total_steps: int, **kw: Any
) -> OneCycleLR:
    """`torch.optim.lr_scheduler.OneCycleLR`. Step per batch."""
    return OneCycleLR(optimizer, max_lr=max_lr, total_steps=total_steps, **kw)


def is_per_batch(scheduler: Any) -> bool:
    from torch.optim.lr_scheduler import CyclicLR

    return isinstance(scheduler, (OneCycleLR, CyclicLR)) or getattr(
        scheduler, "_torchmine_per_batch", False
    )


def _isolated_copy(scheduler: Any) -> Any:
    opt = scheduler.optimizer
    memo: dict[int, Any] = {id(opt.state): defaultdict(dict)}
    for g in opt.param_groups:
        for p in g["params"]:
            memo[id(p)] = torch.zeros(1, requires_grad=True)
    return copy.deepcopy(scheduler, memo)


def simulate_lr(scheduler_or_factory: Any, steps: int, lr: float = 1e-3) -> list[list[float]]:
    """LR per step per param group, without touching the original optimizer/scheduler."""
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    if isinstance(scheduler_or_factory, ReduceLROnPlateau):
        raise ValueError("ReduceLROnPlateau depends on validation metrics and can't be simulated")
    if hasattr(scheduler_or_factory, "optimizer") and hasattr(scheduler_or_factory, "step"):
        sched = _isolated_copy(scheduler_or_factory)
    elif callable(scheduler_or_factory):
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
        sched = scheduler_or_factory(opt)
    else:
        raise TypeError("expected a scheduler or a factory `fn(optimizer) -> scheduler`")
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            out.append([g["lr"] for g in sched.optimizer.param_groups])
            sched.optimizer.step()
            try:
                sched.step()
            except (ValueError, ZeroDivisionError):
                break
    return out


def plot_lr(
    scheduler_or_factory: Any | Callable,
    steps: int,
    save: str | os.PathLike | None = None,
    lr: float = 1e-3,
) -> Any:
    """Plot the LR schedule before training. Never mutates the given scheduler/optimizer.

    Args:
        scheduler_or_factory: a scheduler, or `fn(optimizer) -> scheduler` (dummy SGD at `lr`).
        steps: number of `scheduler.step()` calls to simulate.
    Returns:
        matplotlib Figure.
    """
    from torchmine.viz.plots import plot_lr_curve

    return plot_lr_curve(simulate_lr(scheduler_or_factory, steps, lr), save=save)
