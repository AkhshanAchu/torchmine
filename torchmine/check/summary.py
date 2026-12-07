"""Model summary via forward hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.utils.batch import forward, to_device
from torchmine.utils.device import model_device, resolve_device
from torchmine.utils.params import count_params

_ALL_COLS = ("output_shape", "params", "trainable", "device", "dtype")


@dataclass
class SummaryResult:
    layers: list[dict] = field(default_factory=list)
    total_params: int = 0
    trainable_params: int = 0
    frozen_params: int = 0
    param_mb: float = 0.0
    buffer_mb: float = 0.0
    activation_mb: float = 0.0
    columns: tuple = _ALL_COLS
    model_name: str = ""

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "frozen_params": self.frozen_params,
            "param_mb": self.param_mb,
            "buffer_mb": self.buffer_mb,
            "activation_mb": self.activation_mb,
            "layers": self.layers,
        }

    def __str__(self) -> str:
        rows = []
        for layer in self.layers:
            row = {"layer": "  " * (layer["depth"] - 1) + layer["name"] + f" ({layer['type']})"}
            for c in self.columns:
                row[c] = layer.get(c, "")
            rows.append(row)
        body = _console.table(rows, ["layer", *self.columns], title=self.model_name)
        foot = (
            f"\nTotal params: {self.total_params:,}  trainable: {self.trainable_params:,}  "
            f"frozen: {self.frozen_params:,}\n"
            f"Param size: {self.param_mb:.2f} MB  buffers: {self.buffer_mb:.2f} MB  "
            f"est. forward activations: {self.activation_mb:.2f} MB"
        )
        return body + foot

    __repr__ = __str__


def _shape_of(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return list(out.shape)
    if isinstance(out, dict):
        return {k: _shape_of(v) for k, v in out.items()}
    if isinstance(out, (list, tuple)):
        return [_shape_of(v) for v in out]
    if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
        return {"logits": list(out.logits.shape)}
    return type(out).__name__


def _bytes_of(out: Any) -> int:
    if isinstance(out, torch.Tensor):
        return out.numel() * out.element_size()
    if isinstance(out, dict):
        return sum(_bytes_of(v) for v in out.values())
    if isinstance(out, (list, tuple)):
        return sum(_bytes_of(v) for v in out)
    return 0


def _fmt_shape(s: Any) -> str:
    if isinstance(s, dict):
        return "{" + ", ".join(f"{k}: {_fmt_shape(v)}" for k, v in s.items()) + "}"
    if isinstance(s, list) and s and all(isinstance(x, int) for x in s):
        return "[" + ", ".join(str(x) for x in s) + "]"
    if isinstance(s, list):
        if not s:
            return "[]"
        return "(" + ", ".join(_fmt_shape(x) for x in s) + ")"
    return str(s)


def _vocab_size(model: nn.Module) -> int | None:
    for m in model.modules():
        if isinstance(m, nn.Embedding):
            return m.num_embeddings
    return None


def _make_input(
    model: nn.Module, input_shape: Any, batch_size: int, dtype: Any, device: torch.device
) -> Any:
    if isinstance(input_shape, dict):
        return {k: _make_input(model, v, batch_size, dtype, device) for k, v in input_shape.items()}
    if (
        isinstance(input_shape, (list, tuple))
        and input_shape
        and isinstance(input_shape[0], (list, tuple))
    ):
        return tuple(_make_input(model, s, batch_size, dtype, device) for s in input_shape)
    shape = (batch_size, *tuple(input_shape))
    if dtype is not None and not dtype.is_floating_point:
        high = _vocab_size(model) or 2
        return torch.randint(0, high, shape, dtype=dtype, device=device)
    return torch.randn(shape, dtype=dtype or torch.float32, device=device)


def summary(
    model: nn.Module,
    input_shape: Any = None,
    input_data: Any = None,
    batch_size: int = 2,
    dtype: torch.dtype | None = None,
    device: str = "auto",
    depth: int = 3,
    col: tuple = _ALL_COLS,
    verbose: bool = True,
) -> SummaryResult:
    """Per-layer output shapes, params, device, dtype and memory totals.

    Args:
        input_shape: shape without batch dim, a tuple of shapes, or dict of shapes.
        input_data: a real input (tensor, tuple or dict) used instead of `input_shape`.
        dtype: input dtype; integer dtypes draw random ids in `[0, vocab)` from the first
            `nn.Embedding`.
    """
    dev = model_device(model) if device == "auto" else resolve_device(device)
    was_training = model.training
    records: list[dict] = []
    hooks = []

    def register(module: nn.Module, name: str, d: int) -> None:
        order = len(hooks)

        def hook(mod, inp, out):
            own = (
                list(mod.parameters(recurse=False))
                if len(list(mod.children()))
                else list(mod.parameters())
            )
            n_params = sum(p.numel() for p in mod.parameters())
            n_train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            p0 = next(iter(mod.parameters()), None)
            records.append(
                {
                    "name": name,
                    "type": type(mod).__name__,
                    "depth": d,
                    "output_shape": _fmt_shape(_shape_of(out)),
                    "params": n_params,
                    "trainable": n_train,
                    "own_params": sum(p.numel() for p in own),
                    "device": str(p0.device) if p0 is not None else "",
                    "dtype": str(p0.dtype).replace("torch.", "") if p0 is not None else "",
                    "out_bytes": _bytes_of(out),
                    "leaf": len(list(mod.children())) == 0,
                    "order": order,
                }
            )

        hooks.append(module.register_forward_hook(hook))

    def walk(module: nn.Module, prefix: str, d: int) -> None:
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            register(child, full, d)
            if d < depth:
                walk(child, full, d + 1)

    walk(model, "", 1)

    if input_data is None:
        if input_shape is None:
            for h in hooks:
                h.remove()
            raise ValueError("summary() needs input_shape or input_data")
        input_data = _make_input(model, input_shape, batch_size, dtype, dev)
    else:
        input_data = to_device(input_data, dev)

    try:
        model.eval()
        with torch.no_grad():
            forward(model, input_data)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    records.sort(key=lambda r: r["order"])
    total = count_params(model)
    trainable = count_params(model, trainable_only=True)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    act_bytes = sum(r["out_bytes"] for r in records if r["leaf"])
    res = SummaryResult(
        layers=[
            {k: v for k, v in r.items() if k not in ("out_bytes", "leaf", "own_params", "order")}
            for r in records
        ],
        total_params=total,
        trainable_params=trainable,
        frozen_params=total - trainable,
        param_mb=param_bytes / 2**20,
        buffer_mb=buffer_bytes / 2**20,
        activation_mb=act_bytes / 2**20,
        columns=tuple(col),
        model_name=type(model).__name__,
    )
    _console.echo(str(res), verbose=verbose)
    return res
