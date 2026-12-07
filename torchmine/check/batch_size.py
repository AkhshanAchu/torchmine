"""find_batch_size: largest batch that fits in GPU memory."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from torchmine import _console
from torchmine.check._state import preserved
from torchmine.train.amp import autocast, resolve_amp
from torchmine.utils.batch import compute_loss, forward, logits_of, unpack
from torchmine.utils.device import model_device, resolve_device
from torchmine.utils.params import count_params


def _stack(items: list) -> Any:
    first = items[0]
    if isinstance(first, torch.Tensor):
        return torch.stack(items)
    if isinstance(first, (int, float)):
        return torch.tensor(items)
    if isinstance(first, dict):
        return {k: _stack([it[k] for it in items]) for k in first}
    if isinstance(first, (tuple, list)):
        return type(first)(_stack([it[i] for it in items]) for i in range(len(first)))
    return items


def _make_batch(source: Any, bs: int, device: torch.device) -> tuple[Any, Any]:
    if isinstance(source, (tuple, list)) and all(isinstance(s, int) for s in source):
        return torch.randn(bs, *source, device=device), None
    if isinstance(source, torch.Size):
        return torch.randn(bs, *source, device=device), None
    sample = source[0]
    batch = _stack([sample] * bs)
    from torchmine.utils.batch import to_device

    inputs, targets, _ = unpack(batch)
    return to_device(inputs, device), to_device(targets, device)


def _is_oom(e: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
    return (oom_cls and isinstance(e, oom_cls)) or "out of memory" in str(e).lower()


def _heuristic(n_params: int) -> int:
    if n_params < 10_000_000:
        return 64
    if n_params < 100_000_000:
        return 32
    return 8


def find_batch_size(
    model: nn.Module,
    dataset_or_input_shape: Any,
    loss_fn: Callable | None = None,
    start: int = 2,
    max_bs: int = 4096,
    margin: float = 0.1,
    amp: bool = False,
    device: str = "auto",
    verbose: bool = True,
) -> int:
    """Double the batch until OOM, binary-search the edge, keep a `margin` safety buffer.

    Args:
        dataset_or_input_shape: a Dataset (its first sample is repeated) or an input shape
            without the batch dim.
    Returns:
        Batch size, rounded down to a multiple of 8 when >= 8. On CPU/MPS a heuristic.
    """
    dev = model_device(model) if device == "auto" else resolve_device(device)
    n_params = count_params(model)
    limit = max_bs
    if (
        hasattr(dataset_or_input_shape, "__len__")
        and hasattr(dataset_or_input_shape, "__getitem__")
        and not isinstance(dataset_or_input_shape, (tuple, list, torch.Size))
    ):
        limit = min(max_bs, len(dataset_or_input_shape))
    if dev.type != "cuda":
        bs = min(_heuristic(n_params), limit)
        _console.warn(
            f"find_batch_size: no CUDA device; using heuristic batch_size={bs} "
            f"for a {n_params / 1e6:.1f}M-param model (memory probing needs a GPU).",
            verbose=verbose,
        )
        return bs
    amp_cfg = resolve_amp(amp, dev, verbose=False)

    def fits(bs: int) -> bool:
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-6)
        try:
            inputs, targets = _make_batch(dataset_or_input_shape, bs, dev)
            with autocast(amp_cfg):
                out = forward(model, inputs)
                if loss_fn is not None and targets is not None:
                    loss = compute_loss(loss_fn, out, targets)
                else:
                    o = logits_of(out)
                    loss = o.float().mean() if isinstance(o, torch.Tensor) else None
            if loss is not None:
                loss.backward()
                opt.step()
            torch.cuda.synchronize(dev)
            return True
        except RuntimeError as e:
            if _is_oom(e):
                return False
            raise
        finally:
            model.zero_grad(set_to_none=True)
            del opt
            torch.cuda.empty_cache()

    with preserved(model):
        model.train()
        good, bad = 0, None
        bs = start
        while bs <= limit:
            if fits(bs):
                good = bs
                bs *= 2
            else:
                bad = bs
                break
        if good and bad is None and good < limit:
            if fits(limit):
                good = limit
            else:
                bad = limit
        if bad is not None and good:
            lo, hi = good, bad
            while hi - lo > max(1, lo // 16):
                mid = (lo + hi) // 2
                if fits(mid):
                    lo = mid
                else:
                    hi = mid
            good = lo
    if not good:
        _console.warn(f"find_batch_size: even batch_size={start} does not fit.", verbose=verbose)
        return 1
    final = int(good * (1 - margin))
    if final >= 8:
        final -= final % 8
    final = max(1, final)
    _console.echo(
        f"find_batch_size: largest fitting batch {good}; using {final} "
        f"({margin:.0%} margin, rounded to a multiple of 8).",
        verbose=verbose,
    )
    return final
