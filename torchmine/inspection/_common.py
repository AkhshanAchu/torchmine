"""Shared result type and output collection for inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.utils.batch import forward, logits_of, to_device, unpack
from torchmine.utils.device import model_device, resolve_device


@dataclass
class Section:
    """One inspection result: `data` (numbers), `notes` (warnings/verdicts), optional `rows`."""

    title: str
    data: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    figures: dict = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def to_dict(self) -> dict:
        from torchmine.utils.run_dir import to_jsonable

        return to_jsonable(
            {"title": self.title, "data": self.data, "notes": self.notes, "rows": self.rows}
        )

    def __str__(self) -> str:
        parts = [f"== {self.title} =="]
        if self.rows:
            parts.append(_console.table(self.rows[:40]))
            if len(self.rows) > 40:
                parts.append(f"... {len(self.rows) - 40} more rows")
        for k, v in self.data.items():
            if isinstance(v, (int, float, str)) or v is None:
                parts.append(f"{k}: {_console._fmt(v) if isinstance(v, float) else v}")
        parts += [f"{_console.ICONS['warn'] if '→' in n else '-'} {n}" for n in self.notes]
        return "\n".join(parts)

    __repr__ = __str__


def resolve(model: nn.Module, device: Any) -> torch.device:
    return model_device(model) if device in (None, "auto") else resolve_device(device)


@torch.no_grad()
def collect(
    model: nn.Module,
    dl: Any,
    device: Any = "auto",
    batch_fn: Callable | None = None,
    max_batches: int | None = None,
    keep_inputs: int = 0,
) -> dict:
    """Run the model in eval mode; returns logits, targets (CPU) and up to `keep_inputs` inputs."""
    dev = resolve(model, device)
    was = model.training
    model.eval()
    outs, tgts, inputs = [], [], []
    kept = 0
    try:
        for i, batch in enumerate(dl):
            if max_batches is not None and i >= max_batches:
                break
            x, y, _ = unpack(batch, batch_fn, dev)
            out = logits_of(forward(model, to_device(x, dev)))
            outs.append(out.detach().float().cpu())
            if y is not None:
                tgts.append(y.detach().cpu() if isinstance(y, torch.Tensor) else torch.as_tensor(y))
            if kept < keep_inputs and isinstance(x, torch.Tensor):
                take = x[: keep_inputs - kept].detach().cpu()
                inputs.append(take)
                kept += take.shape[0]
    finally:
        model.train(was)
    return {
        "logits": torch.cat(outs) if outs else torch.empty(0),
        "targets": torch.cat(tgts) if tgts else None,
        "inputs": torch.cat(inputs) if inputs else None,
    }
