"""embeddings: collect a layer's features and write them to the TensorBoard projector."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmine import _console
from torchmine._optional import has
from torchmine.inspection._common import resolve
from torchmine.utils.batch import forward, to_device, unpack


@dataclass
class EmbeddingsResult:
    features: torch.Tensor
    labels: torch.Tensor | None
    log_dir: Path | None = None


def _last_linear(model: nn.Module) -> nn.Module:
    last = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last = m
    if last is None:
        raise ValueError("no nn.Linear found; pass layer explicitly")
    return last


@torch.no_grad()
def embeddings(
    model: nn.Module,
    dl: Any,
    layer: nn.Module | None = None,
    max_samples: int = 2000,
    log_dir: str | os.PathLike | None = None,
    classes: list | None = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> EmbeddingsResult:
    """Features entering `layer` (default: the input to the last Linear) for up to
    `max_samples` samples; writes to the TensorBoard projector when `log_dir` is given."""
    dev = resolve(model, device)
    layer = layer or _last_linear(model)
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    thumbs: list[torch.Tensor] = []
    cur: dict[str, torch.Tensor] = {}
    h = layer.register_forward_hook(lambda m, inp, out: cur.__setitem__("f", inp[0]))
    was = model.training
    model.eval()
    n = 0
    try:
        for batch in dl:
            x, y, _ = unpack(batch, batch_fn, dev)
            forward(model, to_device(x, dev))
            f = cur["f"].detach().float().flatten(1).cpu()
            take = min(f.shape[0], max_samples - n)
            feats.append(f[:take])
            if isinstance(y, torch.Tensor):
                labels.append(y[:take].cpu())
            if isinstance(x, torch.Tensor) and x.dim() == 4:
                t = x[:take].detach().float().cpu()
                t = (t - t.amin((1, 2, 3), keepdim=True)) / (
                    t.amax((1, 2, 3), keepdim=True) - t.amin((1, 2, 3), keepdim=True)
                ).clamp(min=1e-12)
                thumbs.append(
                    F.interpolate(t[:, :3], size=(32, 32), mode="bilinear", align_corners=False)
                )
            n += take
            if n >= max_samples:
                break
    finally:
        h.remove()
        model.train(was)
    res = EmbeddingsResult(torch.cat(feats), torch.cat(labels) if labels else None)
    if log_dir is not None:
        if not has("tensorboard"):
            _console.warn(
                "tensorboard not installed; embeddings not written. pip install torchmine[tb]",
                verbose=verbose,
            )
            return res
        from torch.utils.tensorboard import SummaryWriter

        res.log_dir = Path(log_dir)
        meta = None
        if res.labels is not None:
            meta = [
                str(classes[int(i)]) if classes and int(i) < len(classes) else str(int(i))
                for i in res.labels.reshape(-1)
            ]
        w = SummaryWriter(str(res.log_dir))
        w.add_embedding(
            res.features,
            metadata=meta,
            label_img=torch.cat(thumbs) if thumbs else None,
            tag="embeddings",
        )
        w.close()
        _console.echo(
            f"embeddings: {res.features.shape[0]} x {res.features.shape[1]} written to "
            f"{res.log_dir} (open TensorBoard → Projector)",
            verbose=verbose,
        )
    return res
