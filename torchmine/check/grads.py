"""grad_check: per-parameter gradient health."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch.nn as nn

from torchmine import _console
from torchmine.check._state import preserved
from torchmine.check.result import CheckResult
from torchmine.check.smoke import _prepare
from torchmine.utils.batch import compute_loss, forward

VANISH = 1e-7
EXPLODE = 1e3


def grad_check(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable | None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Find disconnected (None-grad), vanishing, exploding and non-finite gradients."""
    name = "grad_check"
    with preserved(model):
        inputs, targets, _ = _prepare(model, batch, device, batch_fn)
        model.train()
        model.zero_grad(set_to_none=True)
        try:
            loss = compute_loss(loss_fn, forward(model, inputs), targets)
            loss.backward()
        except Exception as e:
            return CheckResult(
                name,
                "fail",
                f"backward failed: {type(e).__name__}",
                "run smoke_test for a translated error",
            ).print(verbose)
        rows, missing, vanishing, exploding, nonfinite = [], [], [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                rows.append({"param": pname, "grad_norm": "frozen"})
                continue
            if p.grad is None:
                missing.append(pname)
                rows.append({"param": pname, "grad_norm": "None"})
                continue
            g = p.grad.detach().float()
            norm = float(g.norm())
            rows.append({"param": pname, "grad_norm": norm})
            if not math.isfinite(norm):
                nonfinite.append(pname)
            elif norm < VANISH:
                vanishing.append(pname)
            elif norm > EXPLODE:
                exploding.append(pname)
    norms = [
        r["grad_norm"]
        for r in rows
        if isinstance(r["grad_norm"], float)
        and math.isfinite(r["grad_norm"])
        and r["grad_norm"] > 0
    ]
    ratio = max(norms) / min(norms) if norms else float("nan")
    data = {
        "table": rows,
        "missing": missing,
        "vanishing": vanishing,
        "exploding": exploding,
        "nonfinite": nonfinite,
        "max_min_ratio": ratio,
    }

    def names(lst: list[str]) -> str:
        return ", ".join(lst[:5]) + (f" (+{len(lst) - 5} more)" if len(lst) > 5 else "")

    if missing:
        res = CheckResult(
            name,
            "fail",
            f"no gradient reaches: {names(missing)}",
            "these layers are disconnected from the loss: check for .detach(), "
            "torch.no_grad(), layers defined but unused in forward(), or "
            "outputs not used in the loss",
            data,
        )
    elif nonfinite:
        res = CheckResult(
            name,
            "fail",
            f"non-finite gradients in: {names(nonfinite)}",
            "lower the learning rate, add grad_clip, check for log(0)/sqrt(0)",
            data,
        )
    elif exploding:
        res = CheckResult(
            name,
            "warn",
            f"large gradients (>{EXPLODE:g}) in: {names(exploding)}",
            "use grad_clip=1.0, a lower lr, or normalization layers; check input scaling",
            data,
        )
    elif vanishing:
        res = CheckResult(
            name,
            "warn",
            f"vanishing gradients (<{VANISH:g}) in: {names(vanishing)}",
            "use residual connections / normalization, ReLU-family activations, or a better init",
            data,
        )
    else:
        res = CheckResult(
            name,
            "ok",
            f"{len(norms)} params have healthy grads (max/min norm ratio {ratio:.3g})",
            None,
            data,
        )
    res.print(verbose)
    if verbose and res.status != "ok":
        _console.echo(_console.table(rows), level="debug")
    return res


def grad_norms(model: nn.Module) -> dict[str, float]:
    """Current per-parameter grad norms (None grads skipped)."""
    return {
        n: float(p.grad.detach().float().norm())
        for n, p in model.named_parameters()
        if p.grad is not None
    }
