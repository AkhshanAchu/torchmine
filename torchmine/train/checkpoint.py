"""Checkpoint save/load."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from torchmine.utils.seed import get_rng_states, set_rng_states


def torch_load(path: str | os.PathLike, map_location: Any = "cpu") -> Any:
    """`torch.load` for our own trusted checkpoints (they contain RNG states and history)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def save_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    ema: Any = None,
    rng: bool = True,
    **extra: Any,
) -> Path:
    """Save model/optimizer/scheduler/scaler/EMA state, RNG states and any extra fields."""
    state: dict[str, Any] = {"model": model.state_dict()}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if ema is not None:
        state["ema"] = ema.state_dict()
    if rng:
        state["rng_states"] = get_rng_states()
    state.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module | None = None,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    ema: Any = None,
    restore_rng: bool = False,
    strict: bool = True,
) -> dict:
    """Load a checkpoint into the given objects. Returns the raw checkpoint dict."""
    ckpt = torch_load(path)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        ckpt = {"model": ckpt}
    if model is not None:
        model.load_state_dict(ckpt["model"], strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    if restore_rng and "rng_states" in ckpt:
        set_rng_states(ckpt["rng_states"])
    return ckpt
