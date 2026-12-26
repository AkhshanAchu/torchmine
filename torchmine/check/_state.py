"""Save/restore model and optimizer state around checks."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator
from typing import Any, Callable

import torch
import torch.nn as nn


@contextlib.contextmanager
def preserved(model: nn.Module, optimizer: Any = None) -> Iterator[None]:
    """Restore weights, buffers, train/eval flags, `.grad`s and optimizer state on exit."""
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    modes = {m: m.training for m in model.modules()}
    grads = {p: p.grad for p in model.parameters()}
    opt_state = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
    try:
        yield
    finally:
        with torch.no_grad():
            model.load_state_dict(state)
        for m, t in modes.items():
            m.training = t
        for p, g in grads.items():
            p.grad = g
        if optimizer is not None:
            optimizer.load_state_dict(opt_state)


def shapes(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return f"{tuple(obj.shape)} {str(obj.dtype).replace('torch.', '')}"
    if isinstance(obj, dict):
        return {k: shapes(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [shapes(v) for v in obj]
    return type(obj).__name__


def bind(fn: Callable, **kw: Any) -> Callable:
    """Hook wrapper that forwards fixed keyword arguments."""

    def hook(*args):
        return fn(*args, **kw)

    return hook
