"""check_init: activation statistics through depth."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine.check._state import preserved
from torchmine.check.result import CheckResult
from torchmine.check.smoke import _prepare
from torchmine.utils.batch import forward

_SKIP = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.Identity,
    nn.Flatten,
    nn.Unflatten,
)


def check_init(
    model: nn.Module,
    batch: Any,
    device: str = "auto",
    batch_fn: Callable | None = None,
    low: float = 1e-3,
    high: float = 1e3,
    verbose: bool = True,
) -> CheckResult:
    """Record each leaf layer's output std; flag collapse or explosion with depth."""
    name = "check_init"
    stats: list[dict] = []
    hooks = []
    for lname, m in model.named_modules():
        if lname == "" or len(list(m.children())) or isinstance(m, _SKIP):
            continue

        def hook(mod, inp, out, lname=lname):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel() > 1:
                t = t.detach().float()
                stats.append(
                    {
                        "layer": lname,
                        "type": type(mod).__name__,
                        "mean": float(t.mean()),
                        "std": float(t.std()),
                    }
                )

        hooks.append(m.register_forward_hook(hook))
    with preserved(model):
        inputs, _, _ = _prepare(model, batch, device, batch_fn)
        model.train()
        try:
            with torch.no_grad():
                forward(model, inputs)
        except Exception as e:
            return CheckResult(
                name,
                "fail",
                f"forward failed: {type(e).__name__}",
                "run smoke_test for a translated error",
            ).print(verbose)
        finally:
            for h in hooks:
                h.remove()
    if not stats:
        return CheckResult(name, "ok", "no float activations to inspect").print(verbose)
    stds = [s["std"] for s in stats]
    first, last = stds[0], stds[-1]
    ratio = last / first if first > 0 else float("inf")
    data = {"layers": stats, "first_std": first, "last_std": last, "ratio": ratio}
    collapsed = [s["layer"] for s in stats if s["std"] < low]
    exploded = [s["layer"] for s in stats if s["std"] > high]
    fix = (
        "use Kaiming init for ReLU nets (nn.init.kaiming_normal_), Xavier for tanh, add "
        "normalization layers (BatchNorm/LayerNorm), or rescale inputs"
    )
    if collapsed:
        return CheckResult(
            name, "warn", f"activation std collapses below {low:g} at `{collapsed[0]}`", fix, data
        ).print(verbose)
    if exploded:
        return CheckResult(
            name, "warn", f"activation std explodes above {high:g} at `{exploded[0]}`", fix, data
        ).print(verbose)
    if ratio < 0.01 or ratio > 100:
        return CheckResult(
            name, "warn", f"activation std changes {ratio:.3g}x from first to last layer", fix, data
        ).print(verbose)
    return CheckResult(
        name,
        "ok",
        f"activation std {first:.3g} → {last:.3g} across {len(stats)} layers",
        None,
        data,
    ).print(verbose)
