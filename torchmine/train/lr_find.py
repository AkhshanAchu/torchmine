"""Learning-rate range test."""

from __future__ import annotations

import contextlib
import copy
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from torchmine import _console
from torchmine.train.amp import AmpConfig, autocast
from torchmine.utils.batch import compute_loss, forward, to_device, unpack
from torchmine.utils.device import model_device


@dataclass
class LRFindResult:
    lrs: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    suggestion: float | None = None

    def plot(self, save: str | os.PathLike | None = None) -> Any:
        from torchmine.viz.plots import plot_lr_find

        return plot_lr_find(self, save=save)


def _suggest(lrs: list[float], losses: list[float]) -> float | None:
    if len(losses) < 5:
        return None
    # skip the noisy start and the divergence tail
    lo, hi = max(1, len(losses) // 10), max(2, len(losses) - max(1, len(losses) // 20))
    lg = np.log10(np.asarray(lrs[lo:hi]))
    ls = np.asarray(losses[lo:hi])
    if len(ls) < 3:
        return None
    grad = np.gradient(ls, lg)
    return float(10 ** lg[int(np.argmin(grad))])


def lr_find(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable | None,
    train_dl: Any,
    start_lr: float = 1e-7,
    end_lr: float = 10.0,
    steps: int = 100,
    smooth: float = 0.98,
    diverge: float = 4.0,
    device: Any = None,
    batch_fn: Callable | None = None,
    amp: AmpConfig | None = None,
    verbose: bool = True,
) -> LRFindResult:
    """Exponentially increase LR, record smoothed loss, then restore model and optimizer."""
    device = device or model_device(model)
    model_state = copy.deepcopy(model.state_dict())
    opt_state = copy.deepcopy(optimizer.state_dict())
    was_training = model.training
    lrs_before = [g["lr"] for g in optimizer.param_groups]
    mult = (end_lr / start_lr) ** (1 / max(1, steps - 1))
    res = LRFindResult()
    avg, best = 0.0, math.inf
    it = iter(train_dl)
    model.train()
    try:
        for i in range(steps):
            lr = start_lr * mult**i
            for g in optimizer.param_groups:
                g["lr"] = lr
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_dl)
                batch = next(it)
            inputs, targets, _ = unpack(batch, batch_fn, device)
            inputs, targets = to_device(inputs, device), to_device(targets, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(amp) if amp is not None else contextlib.nullcontext():
                loss = compute_loss(loss_fn, forward(model, inputs), targets)
            loss.backward()
            optimizer.step()
            v = float(loss.detach())
            if not math.isfinite(v):
                break
            avg = smooth * avg + (1 - smooth) * v
            smoothed = avg / (1 - smooth ** (i + 1))
            res.lrs.append(lr)
            res.losses.append(smoothed)
            best = min(best, smoothed)
            if i > 5 and smoothed > diverge * best:
                break
    finally:
        model.load_state_dict(model_state)
        optimizer.load_state_dict(opt_state)
        for g, lr in zip(optimizer.param_groups, lrs_before):
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)
    res.suggestion = _suggest(res.lrs, res.losses)
    if res.suggestion is not None:
        _console.echo(
            f"LR finder: suggested lr ≈ {res.suggestion:.2e} "
            "(steepest descent of smoothed loss; a heuristic, try ±3x).",
            verbose=verbose,
        )
    return res
