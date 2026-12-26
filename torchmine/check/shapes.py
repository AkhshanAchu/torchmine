"""check_shapes: layer-by-layer shape trace that pinpoints the failing layer."""

from __future__ import annotations

import traceback
import warnings
from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.check._state import bind, preserved
from torchmine.check.result import CheckResult
from torchmine.check.smoke import _prepare, translate_error
from torchmine.check.summary import _fmt_shape, _shape_of
from torchmine.utils.batch import compute_loss, forward, logits_of


def _layer_hint(mod: nn.Module, inp: Any) -> str | None:
    x = inp[0] if isinstance(inp, (tuple, list)) and inp else inp
    if not isinstance(x, torch.Tensor):
        return None
    shape = list(x.shape)
    if isinstance(mod, nn.Linear) and x.dim() >= 1 and shape[-1] != mod.in_features:
        return (
            f"expects in_features={mod.in_features} but got {shape[-1]} (input {shape}); "
            f"set in_features={shape[-1]} or fix the flatten/reshape before it"
        )
    if isinstance(mod, nn.modules.conv._ConvNd):
        nd = len(mod.kernel_size)
        if x.dim() not in (nd + 1, nd + 2):
            return f"expects a {nd + 2}D input (N, C, spatial...) but got {x.dim()}D {shape}"
        c = shape[-nd - 1]
        if c != mod.in_channels:
            return (
                f"expects in_channels={mod.in_channels} but got {c} (input {shape}); "
                "check in_channels and that the layout is channels-first"
            )
        small = [s for s, k in zip(shape[-nd:], mod.kernel_size) if s < k]
        if small and mod.padding in (0, (0,) * nd):
            return f"spatial size {shape[-nd:]} is smaller than kernel {list(mod.kernel_size)}"
    if isinstance(mod, nn.modules.batchnorm._BatchNorm) and x.dim() >= 2:
        if shape[1] != mod.num_features:
            return f"expects num_features={mod.num_features} but got {shape[1]} channels"
        if mod.training and x.numel() // shape[1] <= 1:
            return "BatchNorm in train mode needs more than 1 value per channel (batch size 1?)"
    if isinstance(mod, nn.LayerNorm):
        ns = list(mod.normalized_shape)
        if shape[-len(ns) :] != ns:
            return f"normalized_shape={ns} does not match the trailing dims of {shape}"
    if isinstance(mod, nn.Embedding) and not x.dtype.is_floating_point and x.numel():
        hi = int(x.max())
        if hi >= mod.num_embeddings or int(x.min()) < 0:
            return f"ids range up to {hi} but num_embeddings={mod.num_embeddings}"
    if isinstance(mod, nn.Embedding) and x.dtype.is_floating_point:
        return "Embedding inputs must be integer ids; cast with x.long()"
    return None


def check_shapes(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable | None = None,
    depth: int | None = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Trace input → output shape through every layer and point at where a shape breaks.

    Args:
        batch: one batch, or a bare input tensor / tuple / dict.
        loss_fn: if given, also checks the final output against the targets.
        depth: deepest module level to show; ``None`` shows every module.
    """
    name = "check_shapes"
    steps: list[dict] = []
    stack: list[dict] = []
    hooks = []

    def pre(mod, inp, kwargs, *, qual, d):
        shown = list(inp) if len(inp) != 1 or kwargs else inp[0]
        if kwargs:
            shown = [*shown, {k: v for k, v in kwargs.items() if v is not None}]
        rec = {
            "layer": qual,
            "type": type(mod).__name__,
            "depth": d,
            "input": _fmt_shape(_shape_of(shown)),
            "output": "",
            "status": "running",
            "show": depth is None or d <= depth,
            "_mod": mod,
            "_inp": inp or tuple(kwargs.values()),
        }
        steps.append(rec)
        stack.append(rec)

    def post(mod, inp, out, *, qual, d):
        for i in range(len(stack) - 1, -1, -1):
            if stack[i]["_mod"] is mod:
                rec = stack.pop(i)
                rec["output"] = _fmt_shape(_shape_of(out))
                rec["status"] = "ok"
                rec["_inp"] = None
                break

    for qual, mod in model.named_modules():
        if qual == "":
            continue
        d = qual.count(".") + 1
        hooks.append(mod.register_forward_pre_hook(bind(pre, qual=qual, d=d), with_kwargs=True))
        hooks.append(mod.register_forward_hook(bind(post, qual=qual, d=d)))

    inputs = targets = outputs = None
    status, message, fix = "ok", "", None
    data: dict[str, Any] = {}
    with preserved(model):
        try:
            inputs, targets, _ = _prepare(model, batch, device, batch_fn)
            model.train()
            with torch.no_grad():
                outputs = forward(model, inputs)
        except Exception as e:
            data["error"] = f"{type(e).__name__}: {e}"
            data["traceback"] = traceback.format_exc()
            culprit = stack[-1] if stack else None
            if culprit is not None:
                culprit["status"] = "error"
                for rec in stack[:-1]:
                    rec["status"] = "error (inside)"
                hint = _layer_hint(culprit["_mod"], culprit["_inp"])
                tmsg, tfix = translate_error(e, model, inputs, targets)
                where = f"`{culprit['layer']}` ({culprit['type']}) with input {culprit['input']}"
                message = f"fails at {where}: {hint or tmsg}"
                fix = tfix if hint is None else None
                data["failed_at"] = culprit["layer"]
            else:
                done = [r for r in steps if r["status"] == "ok"]
                last = done[-1] if done else None
                after = (
                    f" after `{last['layer']}` (output {last['output']})" if last else " at start"
                )
                tmsg, tfix = translate_error(e, model, inputs, targets)
                message = f"fails in {type(model).__name__}.forward itself{after}: {tmsg}"
                fix = "check the reshape/view/cat between layers there"
                data["failed_at"] = f"{type(model).__name__}.forward"
            status = "fail"
        finally:
            for h in hooks:
                h.remove()

        if status == "ok":
            data["output"] = _fmt_shape(_shape_of(outputs))
            message = f"{len(steps)} module calls, input {_fmt_shape(_shape_of(inputs))} → "
            message += f"output {data['output']}"
            if loss_fn is not None and targets is not None:
                status, extra, fix = _check_loss(model, loss_fn, outputs, inputs, targets)
                message += extra
                data["target"] = _fmt_shape(_shape_of(targets))

    rows = [
        {
            "layer": "  " * (r["depth"] - 1) + r["layer"],
            "type": r["type"],
            "input": r["input"],
            "output": r["output"] or "—",
            "": {"ok": "", "error": "❌", "error (inside)": "↳", "running": "?"}[r["status"]],
        }
        for r in steps
        if r["show"] or r["status"] != "ok"
    ]
    data["steps"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in steps]
    _console.echo(
        _console.table(rows, title=f"Shape trace: {type(model).__name__}"), verbose=verbose
    )
    return CheckResult(name, status, message, fix, data).print(verbose)


def _check_loss(
    model: nn.Module, loss_fn: Callable, outputs: Any, inputs: Any, targets: Any
) -> tuple[str, str, str | None]:
    out = logits_of(outputs)
    pair = f"output {_fmt_shape(_shape_of(out))} vs target {_fmt_shape(_shape_of(targets))}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            loss = compute_loss(loss_fn, outputs, targets)
        except Exception as e:
            tmsg, tfix = translate_error(e, model, inputs, targets, outputs, loss_fn)
            return "fail", f"; loss fails ({pair}): {tmsg}", tfix
    for w in caught:
        if "target size" in str(w.message) or "broadcast" in str(w.message):
            return (
                "warn",
                f"; loss silently broadcasts {pair}",
                "make output and target shapes identical (e.g. squeeze a trailing 1)",
            )
    if isinstance(loss, torch.Tensor) and loss.numel() > 1:
        return "warn", f"; loss is not a scalar (shape {list(loss.shape)})", "reduce with .mean()"
    return "ok", f"; loss ok ({pair})", None
