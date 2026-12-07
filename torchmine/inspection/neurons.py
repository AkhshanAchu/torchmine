"""dead_neurons: units that never activate."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.inspection._common import Section, resolve
from torchmine.utils.batch import forward, to_device, unpack

ACTIVATIONS = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.PReLU,
    nn.RReLU,
    nn.ELU,
    nn.SELU,
    nn.CELU,
    nn.GELU,
    nn.SiLU,
    nn.Mish,
    nn.Hardswish,
    nn.Softplus,
)


def _unit_dim(t: torch.Tensor) -> int:
    # (N,D) and conv maps (N,C,H,W)/(N,C,D,H,W) use dim 1; (N,T,D) sequences use the last dim
    return -1 if t.dim() == 3 else 1


@torch.no_grad()
def dead_neurons(
    model: nn.Module,
    dl: Any,
    max_batches: int = 10,
    device: str = "auto",
    batch_fn: Callable | None = None,
    threshold: float = 0.0,
    verbose: bool = True,
) -> Section:
    """% of units per activation module whose output is <= `threshold` for every sample.

    Only activation *modules* are seen; `F.relu` calls inside forward() are invisible."""
    dev = resolve(model, device)
    alive: dict[str, torch.Tensor] = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, ACTIVATIONS):

            def hook(mod, inp, out, name=name):
                if not isinstance(out, torch.Tensor) or out.dim() < 2:
                    return
                d = _unit_dim(out)
                o = out.detach().movedim(d, -1).reshape(-1, out.shape[d])
                a = (o > threshold).any(0).cpu()
                alive[name] = (
                    alive[name] | a if name in alive and alive[name].shape == a.shape else a
                )

            hooks.append(m.register_forward_hook(hook))
    was = model.training
    model.eval()
    try:
        for i, batch in enumerate(dl):
            if i >= max_batches:
                break
            x, _, _ = unpack(batch, batch_fn, dev)
            forward(model, to_device(x, dev))
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    rows, notes = [], []
    for name, a in alive.items():
        dead = int((~a).sum())
        rows.append(
            {
                "layer": name,
                "units": a.numel(),
                "dead": dead,
                "dead_pct": 100.0 * dead / max(1, a.numel()),
            }
        )
    bad = [r for r in rows if r["dead_pct"] > 10]
    if bad:
        worst = max(bad, key=lambda r: r["dead_pct"])
        notes.append(
            f"{len(bad)} layers have >10% dead units (worst `{worst['layer']}` "
            f"{worst['dead_pct']:.0f}%) → lower lr, use LeakyReLU/GELU, "
            "check init and bias"
        )
    if not hooks:
        notes.append("no activation modules found (functional activations are not hooked)")
    total = sum(r["units"] for r in rows)
    dead_total = sum(r["dead"] for r in rows)
    sec = Section(
        "Dead neurons",
        {
            "dead_pct_total": 100.0 * dead_total / max(1, total),
            "layers": {r["layer"]: r["dead_pct"] for r in rows},
        },
        notes,
        rows,
    )
    _console.echo(str(sec), verbose=verbose)
    return sec
