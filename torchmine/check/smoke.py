"""smoke_test and overfit_one_batch."""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine.check._state import preserved, shapes
from torchmine.check.result import CheckResult
from torchmine.utils.batch import compute_loss, forward, logits_of, to_device, unpack
from torchmine.utils.device import model_device, resolve_device


def _prepare(model: nn.Module, batch: Any, device: Any, batch_fn: Callable | None) -> tuple:
    dev = model_device(model) if device in (None, "auto") else resolve_device(device)
    inputs, targets, _ = unpack(batch, batch_fn, dev)
    return to_device(inputs, dev), to_device(targets, dev), dev


def _last_linear(model: nn.Module) -> tuple[str, nn.Module] | None:
    last = None
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d)):
            last = (name, m)
    return last


def _devices(model: nn.Module, inputs: Any, targets: Any) -> str:
    devs: dict[str, list[str]] = {}
    for n, p in model.named_parameters():
        devs.setdefault(str(p.device), []).append(n)
    parts = [
        f"params on {d}: {', '.join(names[:3])}{'…' if len(names) > 3 else ''}"
        for d, names in devs.items()
    ]

    def dev_of(x):
        if isinstance(x, torch.Tensor):
            return str(x.device)
        if isinstance(x, dict):
            return {k: dev_of(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [dev_of(v) for v in x]
        return None

    parts.append(f"inputs on {dev_of(inputs)}")
    parts.append(f"targets on {dev_of(targets)}")
    return "; ".join(parts)


def translate_error(
    e: BaseException,
    model: nn.Module,
    inputs: Any,
    targets: Any,
    outputs: Any = None,
    loss_fn: Any = None,
) -> tuple[str, str]:
    """Turn a common PyTorch error into (message, fix)."""
    msg = str(e)
    first = msg.strip().splitlines()[0] if msg.strip() else type(e).__name__
    out = logits_of(outputs) if outputs is not None else None
    out_s = shapes(out) if out is not None else "?"
    tgt_s = shapes(targets)
    loss_name = type(loss_fn).__name__ if loss_fn is not None else "loss_fn"

    if re.search(
        r"Target -?\d+ is out of bounds|out of bounds|index out of range|"
        r"device-side assert",
        msg,
        re.I,
    ) and isinstance(targets, torch.Tensor):
        n_out = out.shape[1] if isinstance(out, torch.Tensor) and out.dim() >= 2 else "?"
        tmax = int(targets.max()) if targets.numel() and not targets.is_floating_point() else "?"
        last = _last_linear(model)
        where = f" (`{last[0]}`)" if last else ""
        need = tmax + 1 if isinstance(tmax, int) else "num_classes"
        return (
            f"targets go up to {tmax} but the model outputs {n_out} classes",
            f"set the last layer{where} to output {need} units, or remap labels to "
            "0..num_classes-1",
        )
    if re.search(
        r"result type Float can't be cast|Found dtype Long but expected Float|"
        r"expected.*Float.*but.*Long|not implemented for 'Long'",
        msg,
        re.I,
    ) or (
        "BCE" in loss_name and isinstance(targets, torch.Tensor) and not targets.is_floating_point()
    ):
        return (f"{loss_name} needs float targets, got {tgt_s}", "convert targets with `y.float()`")
    if re.search(
        r"expected scalar type Long|Expected floating point type for target|"
        r"expected.*Long.*but.*Float|\"nll_loss.*\" not implemented for 'Float'|"
        r"multi-target not supported|class probabilities",
        msg,
        re.I,
    ):
        if isinstance(targets, torch.Tensor) and targets.dim() == 2 and targets.shape[1] == 1:
            return (
                f"{loss_name} expects targets of shape (N,), got {tgt_s}",
                "use `targets.squeeze(1).long()`",
            )
        return (
            f"{loss_name} needs integer class indices (torch.long), got targets {tgt_s}",
            "convert targets with `y.long()` (or use BCEWithLogitsLoss for float/multi-label "
            "targets)",
        )
    m = re.search(r"mat1 and mat2 shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)", msg)
    if m:
        got, expected = int(m.group(2)), int(m.group(3))
        layer = next(
            (
                n
                for n, mod in model.named_modules()
                if isinstance(mod, nn.Linear) and mod.in_features == expected
            ),
            None,
        )
        where = f"`{layer}`" if layer else "a Linear layer"
        return (
            f"{where} expects {expected} input features but got {got}",
            f"set in_features={got} on {where}, or check the flatten/reshape before it",
        )
    m = re.search(r"expected input\[([^\]]*)\] to have (\d+) channels, but got (\d+) channels", msg)
    if m:
        return (
            f"a conv layer expects {m.group(2)} input channels but got {m.group(3)} "
            f"(input {m.group(1)})",
            "match in_channels to your data (e.g. grayscale→1, RGB→3) or convert images, "
            "and check the layout is (N, C, H, W)",
        )
    if re.search(
        r"same device|Expected all tensors to be on the same device|"
        r"Input type \(.*\) and weight type \(.*\) should be the same",
        msg,
    ):
        return (
            f"device/dtype mismatch: {_devices(model, inputs, targets)}",
            "move the model and batch to one device: `model.to(dev)`, "
            "`tm.to_device(batch, dev)`; for dtypes, cast inputs with `x.float()`",
        )
    if re.search(
        r"Using a target size|size of tensor a|must match the size|"
        r"shape '\[.*\]' is invalid|doesn't match the broadcast shape|"
        r"Expected input batch_size|target size",
        msg,
        re.I,
    ):
        return (
            f"shape mismatch: outputs {out_s} vs targets {tgt_s}",
            "make the model output the same shape as the targets for this loss "
            "(e.g. squeeze a trailing 1, or match out_features to the target width)",
        )
    if re.search(r"does not require grad|does not have a grad_fn", msg):
        return (
            "loss does not depend on any trainable parameter",
            "don't compute the loss under torch.no_grad(), don't .detach() outputs, "
            "and check parameters have requires_grad=True",
        )
    if re.search(
        r"Expected.*Long.*Int|Embedding.*IntTensor|Expected tensor for argument #1 "
        r"'indices'",
        msg,
    ):
        return ("embedding inputs must be integer ids", "cast inputs with `x.long()`")
    return (
        f"{type(e).__name__}: {first[:300]}",
        "read the traceback in `result.data['traceback']`",
    )


def _nonfinite_hooks(model: nn.Module) -> tuple[list, list]:
    found: list[str] = []
    hooks = []
    for name, m in model.named_modules():
        if len(list(m.children())) or name == "":
            continue

        def hook(mod, inp, out, name=name):
            if found:
                return
            t = out[0] if isinstance(out, (tuple, list)) else out
            if (
                isinstance(t, torch.Tensor)
                and t.is_floating_point()
                and not bool(torch.isfinite(t).all())
            ):
                ins = inp[0] if inp else None
                bad_in = (
                    isinstance(ins, torch.Tensor)
                    and ins.is_floating_point()
                    and not bool(torch.isfinite(ins).all())
                )
                if not bad_in:
                    found.append(name)

        hooks.append(m.register_forward_hook(hook))
    return found, hooks


def smoke_test(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable | None,
    optimizer: Any = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """One forward + backward (+ optimizer step) on `batch`; translates errors into fixes."""
    import traceback

    name = "smoke_test"
    with preserved(model, optimizer):
        inputs, targets, dev = _prepare(model, batch, device, batch_fn)
        outputs = None
        model.train()
        found, hooks = _nonfinite_hooks(model)
        try:
            outputs = forward(model, inputs)
            loss = compute_loss(loss_fn, outputs, targets)
            if not isinstance(loss, torch.Tensor):
                return CheckResult(
                    name,
                    "fail",
                    f"loss_fn returned {type(loss).__name__}",
                    "loss_fn must return a torch.Tensor",
                ).print(verbose)
            if loss.dim() > 0 and loss.numel() > 1:
                return CheckResult(
                    name,
                    "fail",
                    f"loss is not a scalar (shape {tuple(loss.shape)})",
                    "use reduction='mean' or call .mean() on the loss",
                ).print(verbose)
            if not bool(torch.isfinite(loss).all()):
                where = f" first produced by layer `{found[0]}`" if found else ""
                in_bad = _has_nonfinite(inputs)
                fix = (
                    "inputs contain NaN/Inf: clean the data"
                    if in_bad
                    else f"check `{found[0]}` for log(0), sqrt(<0), division by zero or overflow"
                    if found
                    else "check the loss for log(0) or division by zero"
                )
                return CheckResult(
                    name,
                    "fail",
                    f"loss is {float(loss.detach())}{where}",
                    fix,
                    {"layer": found[0] if found else None},
                ).print(verbose)
            loss.backward()
            n_grad = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
            n_req = sum(1 for p in model.parameters() if p.requires_grad)
            if optimizer is not None:
                optimizer.step()
        except Exception as e:
            message, fix = translate_error(e, model, inputs, targets, outputs, loss_fn)
            return CheckResult(
                name,
                "fail",
                message,
                fix,
                {
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                    "input_shapes": shapes(inputs),
                    "target_shapes": shapes(targets),
                    "output_shapes": shapes(logits_of(outputs)) if outputs is not None else None,
                },
            ).print(verbose)
        finally:
            for h in hooks:
                h.remove()
        data = {
            "loss": float(loss.detach()),
            "input_shapes": shapes(inputs),
            "target_shapes": shapes(targets),
            "output_shapes": shapes(logits_of(outputs)),
            "params_with_grad": n_grad,
            "params_requiring_grad": n_req,
        }
        if n_req and n_grad == 0:
            return CheckResult(
                name,
                "fail",
                "backward produced no gradients",
                "the loss is disconnected from the model; run grad_check",
                data,
            ).print(verbose)
        loss_val = float(loss.detach())
        msg = f"forward+backward ok, loss={loss_val:.4g}, output {shapes(logits_of(outputs))}"
        if n_grad < n_req:
            return CheckResult(
                name,
                "warn",
                msg + f"; {n_req - n_grad} params got no grad",
                "run grad_check to see which layers are disconnected",
                data,
            ).print(verbose)
        return CheckResult(name, "ok", msg, None, data).print(verbose)


def _has_nonfinite(x: Any) -> bool:
    if isinstance(x, torch.Tensor):
        return x.is_floating_point() and not bool(torch.isfinite(x).all())
    if isinstance(x, dict):
        return any(_has_nonfinite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_has_nonfinite(v) for v in x)
    return False


def overfit_one_batch(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable | None,
    steps: int = 100,
    lr: float = 1e-3,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Train a deep copy with Adam on one batch; healthy setups drive the loss near zero."""
    name = "overfit_one_batch"
    m = copy.deepcopy(model)
    m.train()
    inputs, targets, _ = _prepare(m, batch, device, batch_fn)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    curve: list[float] = []
    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(loss_fn, forward(m, inputs), targets)
            v = float(loss.detach())
            curve.append(v)
            if not math.isfinite(v):
                break
            loss.backward()
            opt.step()
    except Exception as e:
        return CheckResult(
            name,
            "fail",
            f"{type(e).__name__}: {str(e).splitlines()[0][:200]}",
            "run smoke_test first",
            {"curve": curve},
        ).print(verbose)
    finally:
        del m, opt
    first, last = curve[0], min(curve[-5:]) if curve else float("nan")
    data = {"curve": curve, "initial": first, "final": last, "steps": steps, "lr": lr}
    if not math.isfinite(last):
        return CheckResult(
            name,
            "fail",
            f"loss became non-finite after {len(curve)} steps",
            f"lower the learning rate (lr={lr}) or check for unstable ops",
            data,
        ).print(verbose)
    if last < 0.1 * first or last < 0.05:
        return CheckResult(
            name, "ok", f"loss {first:.4g} → {last:.4g} in {steps} steps", None, data
        ).print(verbose)
    fix = (
        "check that targets match inputs (shuffled labels?), that there's no activation "
        "(softmax/sigmoid) before CrossEntropy/BCEWithLogits, and that layers are not frozen; "
        f"or try more steps / lr={lr * 10:g}"
    )
    status = "warn" if last < 0.5 * first else "fail"
    return CheckResult(
        name, status, f"loss only went {first:.4g} → {last:.4g} in {steps} steps", fix, data
    ).print(verbose)
