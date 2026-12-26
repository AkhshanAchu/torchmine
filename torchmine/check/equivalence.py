"""compare_models: do two models compute the same function?"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine.check._state import preserved
from torchmine.check.result import CheckResult
from torchmine.utils.batch import forward, logits_of, to_device, unpack
from torchmine.utils.device import model_device, resolve_device


def _flatten(obj: Any, path: str = "out") -> list[tuple[str, Any]]:
    if not isinstance(obj, (torch.Tensor, dict, list, tuple)):
        obj = logits_of(obj)
    if isinstance(obj, torch.Tensor):
        return [(path, obj)]
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _flatten(v, f"{path}[{k!r}]")]
    if isinstance(obj, (list, tuple)):
        return [x for i, v in enumerate(obj) for x in _flatten(v, f"{path}[{i}]")]
    return [(path, obj)]


def _cast(obj: Any, dtype: torch.dtype) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: _cast(v, dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast(v, dtype) for v in obj)
    return obj


def _run(model: nn.Module, inputs: Any, device: str, record: bool) -> tuple[Any, dict]:
    dev = model_device(model) if device in (None, "auto") else resolve_device(device)
    p0 = next((p for p in model.parameters() if p.is_floating_point()), None)
    if p0 is not None:
        inputs = _cast(inputs, p0.dtype)
    acts: dict[str, torch.Tensor] = {}
    hooks = []
    if record:
        for qual, mod in model.named_modules():
            if qual == "":
                continue

            def hook(m, i, o, qual=qual):
                t = o[0] if isinstance(o, (tuple, list)) and o else o
                if isinstance(t, torch.Tensor) and qual not in acts:
                    acts[qual] = t.detach().to("cpu", copy=True)

            hooks.append(mod.register_forward_hook(hook))
    with preserved(model):
        model.eval()
        try:
            with torch.no_grad():
                out = forward(model, to_device(inputs, dev))
        finally:
            for h in hooks:
                h.remove()
    return out, acts


def _diff(x: torch.Tensor, y: torch.Tensor, rtol: float, atol: float) -> dict:
    x = x.detach().to("cpu")
    y = y.detach().to("cpu")
    if not (x.is_floating_point() or x.is_complex()) and not (
        y.is_floating_point() or y.is_complex()
    ):
        same = bool(torch.equal(x, y))
        return {"max_abs": 0.0 if same else float("inf"), "max_rel": 0.0, "close": same}
    x64, y64 = x.to(torch.float64), y.to(torch.float64)
    close = bool(torch.allclose(x64, y64, rtol=rtol, atol=atol, equal_nan=True))
    if x64.numel() == 0:
        return {"max_abs": 0.0, "max_rel": 0.0, "close": close}
    d = (x64 - y64).abs()
    d = torch.where(torch.isnan(x64) & torch.isnan(y64), torch.zeros_like(d), d)
    d = torch.nan_to_num(d, nan=float("inf"))
    rel = d / y64.abs().clamp_min(atol if atol > 0 else 1e-12)
    out = {"max_abs": float(d.max()), "max_rel": float(rel.max()), "close": close}
    out["mismatch_%"] = 100.0 * float((d > atol + rtol * y64.abs()).double().mean())
    if x.dim() == 2 and x.shape[1] > 1:
        out["top1_agree_%"] = 100.0 * float((x64.argmax(1) == y64.argmax(1)).double().mean())
    return out


def compare_models(
    a: nn.Module,
    b: nn.Module,
    batch: Any,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    layers: bool = True,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Check that two models give the same outputs on `batch`, in eval mode.

    Args:
        batch: one batch, or a bare input tensor / tuple / dict (targets are ignored).
        rtol, atol: tolerances as in ``torch.allclose``.
        layers: on a mismatch, rerun with hooks and name the first layer (matched by module
            name) whose output differs.
        device: "auto" runs each model on its own device.
    """
    name = "compare_models"
    if rtol < 0 or atol < 0:
        raise ValueError("rtol and atol must be >= 0")
    inputs = unpack(batch, batch_fn, None)[0]
    try:
        out_a, _ = _run(a, inputs, device, record=False)
        out_b, _ = _run(b, inputs, device, record=False)
    except Exception as e:
        return CheckResult(
            name,
            "fail",
            f"forward failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}",
            "run tm.check_shapes on each model",
        ).print(verbose)

    fa, fb = _flatten(out_a), _flatten(out_b)
    if [p for p, _ in fa] != [p for p, _ in fb]:
        return CheckResult(
            name,
            "fail",
            f"outputs have different structure: {[p for p, _ in fa]} vs {[p for p, _ in fb]}",
            "both models must return the same kind of output (tensor, tuple or dict)",
        ).print(verbose)

    outputs = {}
    for (path, x), (_, y) in zip(fa, fb):
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            same = x == y
            outputs[path] = {"max_abs": 0.0 if same else float("inf"), "close": bool(same)}
            continue
        if x.shape != y.shape:
            return CheckResult(
                name,
                "fail",
                f"{path} shapes differ: {list(x.shape)} vs {list(y.shape)}",
                "the models are not interchangeable; check the last layers",
                {"outputs": outputs},
            ).print(verbose)
        outputs[path] = _diff(x, y, rtol, atol)

    data: dict[str, Any] = {"outputs": outputs, "rtol": rtol, "atol": atol}
    worst = max(outputs.items(), key=lambda kv: kv[1]["max_abs"])
    stats = f"max abs diff {worst[1]['max_abs']:.3g}"
    if "max_rel" in worst[1]:
        stats += f", max rel diff {worst[1]['max_rel']:.3g}"
    agree = [v["top1_agree_%"] for v in outputs.values() if "top1_agree_%" in v]
    if agree:
        stats += f", top-1 agreement {min(agree):.1f}%"
    if all(v["close"] for v in outputs.values()):
        return CheckResult(
            name, "ok", f"outputs match ({stats}; rtol={rtol:g}, atol={atol:g})", None, data
        ).print(verbose)

    where = ""
    if layers:
        where, layer_rows = _localize(a, b, inputs, device, rtol, atol)
        data["layers"] = layer_rows
    fix = (
        "if a small difference is expected (fp16, quantization, fused kernels), raise "
        "rtol/atol; otherwise check the weights loaded and eval-mode behavior there"
    )
    msg = f"outputs differ at {worst[0]} ({stats}){where}"
    return CheckResult(name, "fail", msg, fix, data).print(verbose)


def _localize(
    a: nn.Module, b: nn.Module, inputs: Any, device: str, rtol: float, atol: float
) -> tuple[str, list[dict]]:
    try:
        _, acts_a = _run(a, inputs, device, record=True)
        _, acts_b = _run(b, inputs, device, record=True)
    except Exception:
        return "", []
    rows = []
    first = None
    for qual, x in acts_a.items():
        y = acts_b.get(qual)
        if y is None or x.shape != y.shape:
            continue
        d = _diff(x, y, rtol, atol)
        rows.append({"layer": qual, "max_abs": d["max_abs"], "close": d["close"]})
        if first is None and not d["close"]:
            first = qual
    if not rows:
        return "; no layers with matching names and shapes to localize it", rows
    if first is None:
        return f"; all {len(rows)} name-matched layers agree, so it starts after them", rows
    return f"; first differing layer: `{first}`", rows
