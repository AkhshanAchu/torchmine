"""Batch unpacking, device moves and model forward dispatch."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import torch

TARGET_KEYS = ("label", "labels", "target", "targets", "y")


def unpack(batch: Any, batch_fn: Callable | None = None, device: Any = None) -> tuple:
    """Split a batch into `(inputs, targets, extra)`."""
    if batch_fn is not None:
        out = batch_fn(batch, device)
        return out[0], out[1], tuple(out[2:]) if len(out) > 2 else ()
    if isinstance(batch, dict):
        key = next((k for k in TARGET_KEYS if k in batch), None)
        inputs = {k: v for k, v in batch.items() if k != key}
        return inputs, (batch[key] if key else None), ()
    if isinstance(batch, (tuple, list)) and not _is_namedtuple(batch):
        if len(batch) == 0:
            raise ValueError("Empty batch")
        if len(batch) == 1:
            return batch[0], None, ()
        return batch[0], batch[1], tuple(batch[2:])
    return batch, None, ()


def forward(model: torch.nn.Module, inputs: Any) -> Any:
    """Call model with dict → kwargs, tuple → args, else single arg."""
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)) and not _is_namedtuple(inputs):
        return model(*inputs)
    return model(inputs)


def logits_of(outputs: Any) -> Any:
    """Extract logits from HF-style outputs, else return outputs."""
    if isinstance(outputs, dict) and "logits" in outputs:
        return outputs["logits"]
    if hasattr(outputs, "logits") and not isinstance(outputs, torch.Tensor):
        return outputs.logits
    return outputs


def model_loss(outputs: Any) -> torch.Tensor | None:
    """Return `.loss` from HF-style outputs if present."""
    if isinstance(outputs, dict) and "loss" in outputs:
        return outputs["loss"]
    if hasattr(outputs, "loss") and not isinstance(outputs, torch.Tensor):
        return outputs.loss
    return None


def compute_loss(loss_fn: Callable | None, outputs: Any, targets: Any) -> torch.Tensor:
    """Apply loss_fn, or fall back to the model's own `.loss`."""
    if loss_fn is None:
        loss = model_loss(outputs)
        if loss is None:
            raise ValueError("loss_fn is None and the model output has no `.loss`")
        return loss
    return loss_fn(logits_of(outputs), targets)


def to_device(obj: Any, device: Any, non_blocking: bool = True) -> Any:
    """Move tensors inside nested tuples/lists/dicts/namedtuples/dataclasses to `device`."""
    if isinstance(obj, torch.Tensor):
        nb = non_blocking and torch.device(device).type == "cuda"
        return obj.to(device, non_blocking=nb)
    if isinstance(obj, dict):
        return type(obj)((k, to_device(v, device, non_blocking)) for k, v in obj.items())
    if _is_namedtuple(obj):
        return type(obj)(*(to_device(v, device, non_blocking) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device, non_blocking) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changes = {
            f.name: to_device(getattr(obj, f.name), device, non_blocking)
            for f in dataclasses.fields(obj)
            if f.init
        }
        return dataclasses.replace(obj, **changes)
    if hasattr(obj, "to") and callable(obj.to) and hasattr(obj, "keys"):
        return obj.to(device)
    return obj


def batch_size_of(obj: Any) -> int:
    """Best-effort number of samples in a batch component."""
    if isinstance(obj, torch.Tensor):
        return obj.shape[0] if obj.dim() > 0 else 1
    if isinstance(obj, dict):
        for v in obj.values():
            n = batch_size_of(v)
            if n:
                return n
    if isinstance(obj, (list, tuple)) and obj:
        n = batch_size_of(obj[0])
        if n:
            return n
        return len(obj)
    return 0


def first_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def _is_namedtuple(obj: Any) -> bool:
    return isinstance(obj, tuple) and hasattr(obj, "_fields")
