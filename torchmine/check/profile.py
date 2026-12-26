"""profile: per-layer time and memory, plus the top ops from torch.profiler."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.check._state import bind, preserved
from torchmine.check.smoke import _prepare
from torchmine.check.summary import _bytes_of
from torchmine.utils.batch import compute_loss, forward

_SORTS = ("order", "time", "self_time", "memory")
_CONTAINERS = ("Sequential", "ModuleList", "ModuleDict")


@dataclass
class ProfileResult:
    layers: list[dict] = field(default_factory=list)
    ops: list[dict] = field(default_factory=list)
    forward_ms: float = 0.0
    backward_ms: float | None = None
    peak_mb: float | None = None
    device: str = "cpu"
    steps: int = 0
    model_name: str = ""
    sort: str = "self_time"
    top: int | None = 20

    @property
    def bottleneck(self) -> dict | None:
        """Layer with the most self time, ignoring pure containers."""
        real = [r for r in self.layers if r["type"] not in _CONTAINERS]
        return max(real, key=lambda r: r["self_ms"], default=None)

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "device": self.device,
            "steps": self.steps,
            "forward_ms": self.forward_ms,
            "backward_ms": self.backward_ms,
            "peak_mb": self.peak_mb,
            "layers": self.layers,
            "ops": self.ops,
        }

    def __str__(self) -> str:
        key = {
            "order": lambda r: r["order"],
            "time": lambda r: -r["time_ms"],
            "self_time": lambda r: -r["self_ms"],
            "memory": lambda r: -(r["mem_mb"] if r["mem_mb"] is not None else r["out_mb"]),
        }[self.sort]
        layers = sorted(self.layers, key=key)[: self.top]
        cols = ["layer", "type", "calls", "time_ms", "self_ms", "self_%", "out_mb"]
        if any(r["mem_mb"] is not None for r in layers):
            cols.append("mem_mb")
        rows = []
        for r in layers:
            row = {
                k: (f"{v:.1f}" if k == "self_%" else f"{v:.3f}") if isinstance(v, float) else v
                for k, v in r.items()
            }
            if self.sort == "order":
                row["layer"] = "  " * (r["depth"] - 1) + r["layer"]
            rows.append(row)
        title = f"Profile: {self.model_name} on {self.device}, mean of {self.steps} steps"
        out = [_console.table(rows, cols, title=title)]
        if self.ops:
            ops = [
                {k: f"{v:.3f}" if isinstance(v, float) else v for k, v in o.items()}
                for o in self.ops
            ]
            out.append("\n" + _console.table(ops[:10], title="Top ops (torch.profiler)"))
        foot = f"\nforward {self.forward_ms:.2f} ms"
        if self.backward_ms is not None:
            foot += f"  backward {self.backward_ms:.2f} ms"
        if self.peak_mb is not None:
            foot += f"  peak memory {self.peak_mb:.1f} MB"
        b = self.bottleneck
        if b is not None and self.forward_ms > 0:
            foot += (
                f"\nBottleneck: `{b['layer']}` ({b['type']}) takes "
                f"{b['self_%']:.1f}% of forward time"
            )
        out.append(foot)
        return "\n".join(out)

    __repr__ = __str__


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def profile(
    model: nn.Module,
    batch: Any,
    loss_fn: Callable | None = None,
    steps: int = 5,
    warmup: int = 2,
    depth: int | None = None,
    sort: str = "self_time",
    top: int | None = 20,
    ops: bool = True,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> ProfileResult:
    """Time and memory per layer; finds the bottleneck.

    Args:
        loss_fn: if given, profiles a training step (train mode, with backward) instead of
            inference (eval mode, no grad).
        depth: deepest module level to report; ``None`` reports every module.
        sort: "self_time" (default), "time", "memory" or "order" (model order, indented).
        ops: also run torch.profiler once and list the most expensive ops.
    """
    if sort not in _SORTS:
        raise ValueError(f"sort must be one of {_SORTS}, got {sort!r}")
    if steps < 1 or warmup < 0:
        raise ValueError("profile needs steps >= 1 and warmup >= 0")
    inputs, targets, dev = _prepare(model, batch, device, batch_fn)
    train = loss_fn is not None
    cuda = dev.type == "cuda"
    stats: dict[str, dict] = {}
    stack: list[list] = []
    order: dict[str, int] = {}
    recording = [False]
    hooks = []

    def pre(mod, inp, *, qual, d):
        if recording[0]:
            enter = time.perf_counter()
            order.setdefault(qual, len(order))
            _sync(dev)
            mem = torch.cuda.memory_allocated(dev) if cuda else 0
            stack.append([mod, enter, time.perf_counter(), 0.0, mem])

    def post(mod, inp, out, *, qual, d):
        if not recording[0] or not stack or stack[-1][0] is not mod:
            return
        _sync(dev)
        _, enter, t0, child, mem0 = stack.pop()
        dt = time.perf_counter() - t0
        s = stats.setdefault(
            qual,
            {
                "layer": qual,
                "type": type(mod).__name__,
                "depth": d,
                "order": order[qual],
                "calls": 0,
                "time": 0.0,
                "self": 0.0,
                "out": 0,
                "mem": 0,
                "params": sum(p.numel() for p in mod.parameters()),
            },
        )
        s["calls"] += 1
        s["time"] += dt
        s["self"] += dt - child
        s["out"] += _bytes_of(out)
        if cuda:
            s["mem"] += torch.cuda.memory_allocated(dev) - mem0
        if stack:
            # charge the child's hook bookkeeping to the child, not the parent's self time
            stack[-1][3] += time.perf_counter() - enter

    for qual, mod in model.named_modules():
        if qual == "":
            continue
        d = qual.count(".") + 1
        hooks.append(mod.register_forward_pre_hook(bind(pre, qual=qual, d=d)))
        hooks.append(mod.register_forward_hook(bind(post, qual=qual, d=d)))

    fwd_total = 0.0
    bwd_total = 0.0
    peak = None
    op_rows: list[dict] = []

    def step() -> tuple[float, float]:
        model.zero_grad(set_to_none=True)
        _sync(dev)
        t0 = time.perf_counter()
        with torch.set_grad_enabled(train):
            out = forward(model, inputs)
            _sync(dev)
            t1 = time.perf_counter()
            if train:
                compute_loss(loss_fn, out, targets).backward()
                _sync(dev)
        return t1 - t0, time.perf_counter() - t1

    with preserved(model):
        model.train(train)
        try:
            for _ in range(warmup):
                step()
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            recording[0] = True
            for _ in range(steps):
                stack.clear()
                f, b = step()
                fwd_total += f
                bwd_total += b
            recording[0] = False
            if cuda:
                peak = torch.cuda.max_memory_allocated(dev) / 2**20
        finally:
            recording[0] = False
            for h in hooks:
                h.remove()
        if ops:
            op_rows = _top_ops(step, dev)
        model.zero_grad(set_to_none=True)

    fwd_ms = fwd_total / steps * 1e3
    layers = []
    for s in stats.values():
        if depth is not None and s["depth"] > depth:
            continue
        self_ms = s["self"] / steps * 1e3
        layers.append(
            {
                "layer": s["layer"],
                "type": s["type"],
                "depth": s["depth"],
                "order": s["order"],
                "calls": s["calls"] // steps,
                "params": s["params"],
                "time_ms": s["time"] / steps * 1e3,
                "self_ms": self_ms,
                "self_%": 100.0 * self_ms / fwd_ms if fwd_ms > 0 else 0.0,
                "out_mb": s["out"] / steps / 2**20,
                "mem_mb": s["mem"] / steps / 2**20 if cuda else None,
            }
        )
    res = ProfileResult(
        layers=layers,
        ops=op_rows,
        forward_ms=fwd_ms,
        backward_ms=bwd_total / steps * 1e3 if train else None,
        peak_mb=peak,
        device=str(dev),
        steps=steps,
        model_name=type(model).__name__,
        sort=sort,
        top=top,
    )
    _console.echo(str(res), verbose=verbose)
    return res


def _top_ops(step: Callable, dev: torch.device, n: int = 15) -> list[dict]:
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as tprofile

    acts = [ProfilerActivity.CPU]
    if dev.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    try:
        with tprofile(activities=acts) as prof:
            step()
        events = prof.key_averages()
    except Exception as e:
        _console.debug(f"torch.profiler unavailable: {type(e).__name__}: {e}")
        return []
    rows = []
    for ev in events:
        if not ev.key.startswith("aten::"):
            continue
        dev_us = getattr(ev, "self_device_time_total", None)
        if dev_us is None:
            dev_us = getattr(ev, "self_cuda_time_total", 0)
        row = {"op": ev.key, "calls": ev.count, "self_cpu_ms": ev.self_cpu_time_total / 1e3}
        if dev.type == "cuda":
            row["self_cuda_ms"] = dev_us / 1e3
        rows.append(row)
    key = "self_cuda_ms" if dev.type == "cuda" else "self_cpu_ms"
    rows.sort(key=lambda r: -r[key])
    return rows[:n]
