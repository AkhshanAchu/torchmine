"""loader_speed: is data loading the bottleneck?"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine.check._state import preserved
from torchmine.check.result import CheckResult
from torchmine.utils.batch import batch_size_of, compute_loss, forward, to_device, unpack
from torchmine.utils.device import model_device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def loader_speed(
    dl: Any,
    model: nn.Module | None = None,
    batches: int = 20,
    loss_fn: Callable | None = None,
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Time `next(loader)` against forward+backward; warn if data takes > 30% of a step."""
    name = "loader_speed"
    device = model_device(model) if model is not None else torch.device("cpu")
    data_t, comp_t, samples = [], [], 0
    it = iter(dl)
    ctx = preserved(model) if model is not None else contextlib.nullcontext()
    with ctx:
        if model is not None:
            model.train()
        for i in range(batches + 1):
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            t1 = time.perf_counter()
            if model is not None:
                inputs, targets, _ = unpack(batch, batch_fn, device)
                inputs, targets = to_device(inputs, device), to_device(targets, device)
                try:
                    out = forward(model, inputs)
                    if loss_fn is not None or targets is not None:
                        try:
                            loss = compute_loss(loss_fn, out, targets)
                        except Exception:
                            loss = None
                        if loss is not None:
                            loss.backward()
                    model.zero_grad(set_to_none=True)
                except Exception:
                    model = None
                _sync(device)
            t2 = time.perf_counter()
            if i == 0:
                continue
            data_t.append(t1 - t0)
            comp_t.append(t2 - t1)
            inp = unpack(batch, batch_fn, device)[0]
            samples += batch_size_of(inp)
    if not data_t:
        return CheckResult(
            name, "warn", "loader yielded no batches", "check the dataset is not empty"
        ).print(verbose)
    d, c = sum(data_t), sum(comp_t)
    total = d + c
    frac = d / total if total > 0 else 0.0
    data = {
        "data_time": d / len(data_t),
        "compute_time": c / len(comp_t),
        "data_fraction": frac,
        "samples_per_s": samples / total if total > 0 else None,
        "batches": len(data_t),
    }
    nw = getattr(dl, "num_workers", None)
    if model is not None and frac > 0.3:
        cpu = os.cpu_count() or 1
        tips = [
            f"num_workers={min(8, cpu)}" if (nw or 0) < min(8, cpu) else None,
            "pin_memory=True"
            if device.type == "cuda" and not getattr(dl, "pin_memory", False)
            else None,
            "persistent_workers=True" if not getattr(dl, "persistent_workers", False) else None,
        ]
        tip = ", ".join(t for t in tips if t)
        dataset = getattr(dl, "dataset", None)
        is_img = hasattr(dataset, "samples") or hasattr(
            getattr(dataset, "dataset", None), "samples"
        )
        fix = (f"Try {tip}." if tip else "Make __getitem__ cheaper.") + (
            " For images: decode at lower resolution or cache resized copies." if is_img else ""
        )
        return CheckResult(
            name,
            "warn",
            f"data loading is {frac:.0%} of each step "
            f"({data['data_time'] * 1e3:.1f} ms data vs "
            f"{data['compute_time'] * 1e3:.1f} ms compute)",
            fix,
            data,
        ).print(verbose)
    msg = f"{data['data_time'] * 1e3:.1f} ms/batch"
    if model is not None:
        msg += f", {frac:.0%} of step time"
    if data["samples_per_s"]:
        msg += f", {data['samples_per_s']:.0f} samples/s"
    return CheckResult(name, "ok", msg, None, data).print(verbose)
